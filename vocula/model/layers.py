"""Shared neural network layers of Vocula."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ============================================================================================
# Helpers
# ============================================================================================


def length_mask(lengths: Tensor, size: int | None = None, step: int = 1) -> Tensor:
    """Mask ``bool [B, L]``: ``True`` where position ``i·step`` lies inside ``lengths[b]``;
    ``size`` is L (max otherwise). ``step`` is the position step in length units (STFT frames
    over samples)."""
    if size is None:
        size = -(-int(lengths.max()) // step)
    return torch.arange(size, device=lengths.device)[None, :] * step < lengths[:, None]


def apply_mask(x: Tensor, mask: Tensor | None) -> Tensor:
    """Zero the padding: ``x [B, L, D]``, ``mask bool [B, L]``."""
    return x if mask is None else x.masked_fill(~mask[..., None], 0.0)


def masked_mean(x: Tensor, mask: Tensor | None) -> Tensor:
    """Mean over time excluding padding: ``[B, L, D] → [B, D]``.

    This is a whole-phrase operation: fine at the phoneme/syllable rate, not on the frame path.
    """
    if mask is None:
        return x.mean(dim=1)
    count = mask.sum(dim=1, keepdim=True).clamp(min=1).to(x.dtype)
    return apply_mask(x, mask).sum(dim=1) / count


def sinusoidal_embedding(
    t: Tensor, dim: int, max_period: float = 10000.0, scale: float = 1.0
) -> Tensor:
    """Sinusoidal embedding of time or position: ``[...] → [..., dim]`` (sin, then cos).

    For CFM time ``t ∈ [0, 1]`` set ``scale≈1000``: otherwise all frequencies are nearly constant.
    """
    if dim % 2:
        raise ValueError("dim must be even")
    half = dim // 2
    step = -math.log(max_period) / half
    freqs = torch.exp(step * torch.arange(half, device=t.device, dtype=torch.float32))
    args = (t.to(torch.float32) * scale)[..., None] * freqs
    return torch.cat([args.sin(), args.cos()], dim=-1)


def rotary_angles(positions: Tensor, dim: int, base: float = 10000.0) -> tuple[Tensor, Tensor]:
    """Cosines and sines of rotary angles for positions ``[L]``: two ``[L, dim/2]`` tensors."""
    exponent = torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim
    angles = positions.to(torch.float32)[:, None] * base**-exponent
    return angles.cos(), angles.sin()


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate channel pairs ``(x[i], x[i + dim/2])`` by the position angle, ``x [..., L, dim]``.

    After rotation ``q·k`` depends only on the difference between query and key positions.
    """
    x1, x2 = x.chunk(2, dim=-1)
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _ffn(dim: int, mult: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, dim * mult), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * mult, dim)
    )


def _head_dim(dim: int, heads: int) -> int:
    if dim % heads or (dim // heads) % 2:
        raise ValueError("dim must be divisible by heads, and the head width must be even (rotary)")
    return dim // heads


# ============================================================================================
# Conditional normalization
# ============================================================================================


class AdaLN(nn.Module):
    """Per-channel LayerNorm with scale and shift from a condition vector (phrase controls).

    ``cond_dim > 0``: ``y = LN(x)·(1 + W_s·c) + W_b·c``. The projection is zero-initialized, so
    at the start of training the layer equals plain LayerNorm and the condition phases in.
    ``cond`` is ``[B, Dc]`` (one per phrase) or ``[B, L, Dc]``; ``None`` = zero condition.
    ``cond_dim == 0``: plain LayerNorm with learned scale and shift, ``cond`` is ignored
    (so ``ctrl_enabled=False`` needs no different code in callers).
    """

    def __init__(self, dim: int, cond_dim: int = 0, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.to_affine: nn.Linear | None = None
        if cond_dim > 0:
            self.to_affine = nn.Linear(cond_dim, 2 * dim)
            nn.init.zeros_(self.to_affine.weight)
            nn.init.zeros_(self.to_affine.bias)
        else:
            self.weight = nn.Parameter(torch.ones(dim))
            self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor, cond: Tensor | None = None) -> Tensor:
        if self.to_affine is None:
            return F.layer_norm(x, (self.dim,), self.weight, self.bias, self.eps)
        x = F.layer_norm(x, (self.dim,), None, None, self.eps)
        if cond is None:
            affine = self.to_affine.bias
        else:
            affine = self.to_affine(cond if cond.dim() == x.dim() else cond[:, None, :])
        scale, shift = affine.chunk(2, dim=-1)
        return x * (1.0 + scale) + shift


# ============================================================================================
# Convolutional block (encoder, accentor, frame decoder)
# ============================================================================================


class ConvNeXtBlock(nn.Module):
    """Depthwise conv → AdaLN → Linear → GELU → Linear → layer-scale + residual.

    With ``dilation > 1`` this is also the dilated depthwise block of the frame decoder. The
    block's receptive field is exactly ``receptive_field = dilation·(kernel−1)/2`` frames on each
    side: everything except the convolution is per-frame.

    ``layer_scale = 0.1``: the branch gets a noticeable gradient right away, while a stack of ~10
    blocks stays close to identity at the start (on the order of 1/number of blocks). The 1e-6
    value from the original ConvNeXt is meant for hundreds of epochs and slows training at our
    step budget.
    """

    def __init__(
        self,
        dim: int,
        kernel: int = 7,
        expansion: int = 4,
        dilation: int = 1,
        dropout: float = 0.0,
        cond_dim: int = 0,
        layer_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd")
        self.receptive_field = dilation * (kernel - 1) // 2
        self.dw = nn.Conv1d(
            dim, dim, kernel, padding=self.receptive_field, dilation=dilation, groups=dim
        )
        self.norm = AdaLN(dim, cond_dim)
        self.pw1 = nn.Linear(dim, dim * expansion)
        self.pw2 = nn.Linear(dim * expansion, dim)
        self.drop = nn.Dropout(dropout)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale))

    def forward(self, x: Tensor, mask: Tensor | None, cond: Tensor | None = None) -> Tensor:
        # Zeros on padding = zero conv margins: a phrase in a batch computes as if alone.
        y = self.dw(apply_mask(x, mask).transpose(1, 2)).transpose(1, 2)
        y = self.pw2(F.gelu(self.pw1(self.norm(y, cond))))
        return apply_mask(x + self.gamma * self.drop(y), mask)


# ============================================================================================
# Attention
# ============================================================================================


class WindowAttention(nn.Module):
    """Windowed self-attention: position ``i`` sees only ``|i − j| ≤ window``. Finite, exact field.

    O(L·window) memory, no L×L matrix: the sequence is cut into blocks of ``window`` positions,
    a block's queries look at three key blocks (previous, own, next), and a band mask hides the
    rest. Rotary positions are counted within that triple of blocks, so they do not grow with
    phrase length and the result does not depend on absolute position (a chunk with a
    ``window`` margin = the whole phrase up to rounding).
    """

    def __init__(self, dim: int, heads: int, window: int, dropout: float = 0.0) -> None:
        super().__init__()
        if window < 1:
            raise ValueError("window must be >= 1")
        self.heads = heads
        self.window = window
        self.receptive_field = window
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        c = window
        query_pos = torch.arange(c)[:, None] + c  # queries sit in the middle block of the triple
        key_pos = torch.arange(3 * c)[None, :]
        cos, sin = rotary_angles(torch.arange(3 * c), _head_dim(dim, heads))
        self.register_buffer("band", (key_pos - query_pos).abs() <= window, persistent=False)
        self.register_buffer("diag", key_pos == query_pos, persistent=False)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @staticmethod
    def _context(t: Tensor) -> Tensor:
        """``[B, N, H, c, E] → [B, N, H, 3c, E]``: attach neighbor blocks (zeros at the edges)."""
        padded = F.pad(t, (0, 0, 0, 0, 0, 0, 1, 1))  # one block on each side of axis N
        return torch.cat([padded[:, :-2], t, padded[:, 2:]], dim=3)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        b, length, dim = x.shape
        c, h = self.window, self.heads
        if mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        # Pad to a whole number of blocks. Constant pad, dynamic slice: simpler for ONNX.
        n = (length + c - 1) // c
        xp = F.pad(x, (0, 0, 0, c - 1))[:, : n * c]
        valid = F.pad(mask, (0, c - 1))[:, : n * c]

        qkv = self.qkv(xp).view(b, n, c, 3, h, dim // h).permute(3, 0, 1, 4, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, N, H, c, E]
        q = apply_rotary(q, self.cos[c : 2 * c], self.sin[c : 2 * c])
        k = apply_rotary(self._context(k), self.cos, self.sin)
        v = self._context(v)
        key_valid = self._context(valid.view(b, n, 1, c, 1)).transpose(-1, -2)  # [B, N, 1, 1, 3c]
        # A query always sees itself: otherwise a padding query has an empty row and NaN in
        # softmax. For real queries this changes nothing: they are real keys anyway.
        allowed = self.band & (key_valid | self.diag)  # [B, N, 1, c, 3c]
        # Blocks move into the batch axis: 4-D attention ([B·N, H, c, 3c]) is what ONNX handles.
        y = F.scaled_dot_product_attention(
            q.flatten(0, 1),
            k.flatten(0, 1),
            v.flatten(0, 1),
            attn_mask=allowed.flatten(0, 1),
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).reshape(b, n * c, dim)[:, :length]
        return apply_mask(self.out(y), mask)


class SelfAttention(nn.Module):
    """Full self-attention with rotary positions. Only for the syllable and letter rates (O(L²))."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = _head_dim(dim, heads)
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        b, length, dim = x.shape
        qkv = self.qkv(x).view(b, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        cos, sin = rotary_angles(torch.arange(length, device=x.device), self.head_dim)
        q, k, v = apply_rotary(qkv[0], cos, sin), apply_rotary(qkv[1], cos, sin), qkv[2]
        allowed = None
        if mask is not None:
            # An empty phrase (no keys) attends to everything: otherwise NaN; output is zeroed.
            allowed = (mask | ~mask.any(dim=1, keepdim=True))[:, None, None, :]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, dropout_p=self.dropout if self.training else 0.0
        )
        return apply_mask(self.out(y.transpose(1, 2).reshape(b, length, dim)), mask)


# ============================================================================================
# Blocks
# ============================================================================================


class ConformerLiteBlock(nn.Module):
    """Phoneme encoder block: windowed attention + conv module + FFN, all pre-norm.

    Convolution next to attention; a local attention window is enough.
    The conv module is as in Conformer (pointwise ×2 with GLU → depthwise → norm → SiLU →
    pointwise), but BatchNorm is replaced with per-channel LayerNorm: no statistics over time.
    The block's field is ``window + conv_kernel // 2``. The stack owner adds the final norm.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int,
        conv_kernel: int = 15,
        ffn: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if conv_kernel % 2 == 0:
            raise ValueError("conv_kernel must be odd")
        self.receptive_field = window + conv_kernel // 2
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, heads, window, dropout)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_in = nn.Linear(dim, 2 * dim)
        self.conv_dw = nn.Conv1d(dim, dim, conv_kernel, padding=conv_kernel // 2, groups=dim)
        self.conv_mid = nn.LayerNorm(dim)
        self.conv_out = nn.Linear(dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = _ffn(dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x), mask))
        # Pointwise has a bias that is nonzero on padding, so zero it before the convolution.
        y = apply_mask(F.glu(self.conv_in(self.conv_norm(x)), dim=-1), mask)
        y = self.conv_dw(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.conv_out(F.silu(self.conv_mid(y))))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return apply_mask(x, mask)


class WindowAttentionBlock(nn.Module):
    """Windowed attention + FFN with AdaLN: fallback frame decoder block.

    Field is ``window`` frames on each side; it adds to the decoder's convolution field.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        window: int,
        ffn: int = 2,
        dropout: float = 0.0,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.receptive_field = window
        self.attn_norm = AdaLN(dim, cond_dim)
        self.attn = WindowAttention(dim, heads, window, dropout)
        self.ffn_norm = AdaLN(dim, cond_dim)
        self.ffn = _ffn(dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None, cond: Tensor | None = None) -> Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x, cond), mask))
        x = x + self.drop(self.ffn(self.ffn_norm(x, cond)))
        return apply_mask(x, mask)


class TransformerBlock(nn.Module):
    """Full self-attention (rotary) + FFN with AdaLN, pre-norm: for the planner and accentor."""

    def __init__(
        self, dim: int, heads: int, ffn: int = 2, dropout: float = 0.0, cond_dim: int = 0
    ) -> None:
        super().__init__()
        self.attn_norm = AdaLN(dim, cond_dim)
        self.attn = SelfAttention(dim, heads, dropout)
        self.ffn_norm = AdaLN(dim, cond_dim)
        self.ffn = _ffn(dim, ffn, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor | None, cond: Tensor | None = None) -> Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x, cond), mask))
        x = x + self.drop(self.ffn(self.ffn_norm(x, cond)))
        return apply_mask(x, mask)
