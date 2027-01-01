"""Frame-rate stage before the renderer: Gaussian upsampling, position features, decoder."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .layers import AdaLN, ConvNeXtBlock, WindowAttentionBlock, apply_mask, length_mask

if TYPE_CHECKING:
    from ..config import ModelConfig

# Position features of a frame within its token (order is a checkpoint contract).
POSITION_NAMES: tuple[str, ...] = (
    "progress",  # fraction of the token elapsed at the frame center, 0..1
    "sin",  # sin(pi·progress): 0 at token edges, 1 in the middle
    "cos",  # cos(pi·progress): +1 at the start, −1 at the end
    "log_dur",  # log1p(token duration in frames) / LOG_DUR_SCALE
    "pause",  # 1: the token is silent (pause carrier)
    "onset",  # exp(−frames since token start / EDGE_TAU)
    "offset",  # exp(−frames until token end / EDGE_TAU)
)
# Prosody input of the decoder ``[B, F, PROSODY_FEATS]`` (order is a checkpoint contract). All
# five are of order one and prepared by the caller:
PROSODY_NAMES: tuple[str, ...] = (
    "f0",  # F0 spline: semitones from speaker median / Stats.f0_scale_st
    "energy",  # energy contour, Y_ENERGY-normalized (as from units.energy_contour)
    "f0_residual",  # micro-head F0 residual: semitones / ModelConfig.f0_residual_st
    "creak",  # creaky excitation fraction, 0..1 (what goes to Renderer.excitation)
    "jitter",  # jitter amplitude, 0..1
)
PROSODY_FEATS: int = len(PROSODY_NAMES)
# Sixth feature with ``ModelConfig.noise_am``: AM depth of HF noise, 0..1 (fraction
# of ``renderer.NOISE_AM_MAX``). Without the option the decoder input is unchanged: old
# checkpoints still load.
NOISE_AM_NAME = "noise_am"


def prosody_names(cfg: ModelConfig) -> tuple[str, ...]:
    """Decoder prosody input features for a config (order is a checkpoint contract)."""
    return PROSODY_NAMES + ((NOISE_AM_NAME,) if cfg.noise_am else ())


TRUNCATE = 3.0  # Gaussian window, in σ
# Lower bound of σ/duration. Above 1/(2·TRUNCATE): then a token's own frames always lie
# within its ±3σ window with weight at least exp(−3.1), and a weight row is never empty.
RATIO_MIN = 0.2
# Initial σ/duration: the Gaussian variance equals that of a uniform distribution over the
# token span.
RATIO_INIT = 1.0 / math.sqrt(12.0)
LOG_DUR_SCALE = 4.0  # log1p(60 frames) ≈ 4: duration feature of order one
EDGE_TAU = 4.0  # frames (~43 ms): scale of token-edge proximity features


class _Layout(NamedTuple):
    """Token layout in time and the selected frames."""

    dur: Tensor  # [B, T] durations, 0 on padding
    begin: Tensor  # [B, T] token start, frames
    centre: Tensor  # [F'] centers of the selected frames
    owner: Tensor  # [B, F'] token containing the frame center
    inside: Tensor  # [B, F'] frame lies inside the phrase


class GaussianUpsampler(nn.Module):
    """Token states → frames: ``frames[f] = Σ_t w[f, t]·h[t]``.

    A token's weight is a Gaussian of the distance between frame center and token center,
    truncated at ``±3σ`` and normalized over tokens. Parametrization
    ``σ_t = clamp(r_t·d_t, σ_min, σ_max)``, where ``r_t = RATIO_MIN + softplus(head(h_t))`` is the
    token's dimensionless "blur":

    * σ is proportional to duration. Neighbors with equal ``r`` have equal weights exactly at
      the alignment boundary (both edges are ``1/(2r)`` sigmas from their centers), however
      different the durations. With a shared σ the boundary would shift into the longer token by
      ``(d₂ − d₁)/4`` frames and a long vowel would swallow the adjacent plosive. For the same
      reason the Gaussian has no ``1/σ`` density factor: with it the shorter token would win at
      the boundary. Also, a tempo change (all ``d`` scaled by a number) just stretches the
      weight pattern;
    * ``σ_min``: with fractional durations a token shorter than a frame is not lost between
      frame centers;
    * ``σ_max`` bounds the window (tokens per frame). A Gaussian of width ``σ_max`` would not
      reach the edges of a long pause, so a long token has a plateau of width ``d − σ/r`` with
      weight 1 in the middle, and the falloff starts at the plateau edges. The boundaries stay
      in place, and the gradient to ``r`` flows through the plateau width.

    A token's weight is multiplied by ``min(d, 1)``: a zero-frame pause carrier weighs nothing,
    and with fractional durations a token vanishes continuously.

    The weight matrix ``[B, F', T]`` is dense, but costs ``T·D`` multiplications per frame, about
    2% of the decoder cost; 2–3 adjacent tokens are nonzero in a row.

    ``cfg.upsample == "repeat"``: weight 1 for the token owning the frame center (hard repeat,
    ``repeat_interleave`` for integer durations); there is no σ head then.
    """

    POSITION_FEATS: int = len(POSITION_NAMES)

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if not 0.0 < cfg.sigma_min <= cfg.sigma_max:
            raise ValueError("need 0 < sigma_min <= sigma_max")
        self.sigma_min = cfg.sigma_min
        self.sigma_max = cfg.sigma_max
        self.ratio_head: nn.Linear | None = None
        if cfg.upsample == "gauss":
            # Zero weight: at the start of training every token has r = RATIO_INIT and boundaries
            # sit exactly at the alignment; the gradient to the weight is still nonzero.
            self.ratio_head = nn.Linear(cfg.enc_dim, 1)
            nn.init.zeros_(self.ratio_head.weight)
            nn.init.constant_(self.ratio_head.bias, math.log(math.expm1(RATIO_INIT - RATIO_MIN)))

    def _layout(
        self, dur: Tensor, n_tokens: Tensor, n_frames_max: int, start: int, end: int | None
    ) -> _Layout:
        end = n_frames_max if end is None else end
        if not 0 <= start <= end <= n_frames_max:
            raise ValueError(f"frame range [{start}, {end}) is outside [0, {n_frames_max}]")
        n_tok = dur.shape[1]
        dur = dur.to(torch.float32).clamp(min=0.0) * length_mask(n_tokens, n_tok)
        stop = dur.cumsum(dim=1)
        centre = torch.arange(start, end, device=dur.device, dtype=torch.float32) + 0.5
        # The frame owner is the first token ending right of the frame center: the count of
        # ends not right of the center. Zero-frame tokens are skipped automatically. (Comparison
        # instead of searchsorted for ONNX; the [B, F', T] tensor is needed for weights anyway.)
        passed = (centre[None, :, None] >= stop[:, None, :]).sum(dim=-1)
        return _Layout(dur, stop - dur, centre, passed.clamp(max=n_tok - 1), passed < n_tok)

    def _shape(self, h: Tensor, dur: Tensor) -> tuple[Tensor, Tensor]:
        """Blur ``r`` and ``σ`` in frames, both ``[B, T]``."""
        assert self.ratio_head is not None
        ratio = RATIO_MIN + F.softplus(self.ratio_head(h).squeeze(-1).to(torch.float32))
        return ratio, (ratio * dur).clamp(self.sigma_min, self.sigma_max)

    def _weights(self, h: Tensor, lay: _Layout) -> Tensor:
        if self.ratio_head is None:
            index = torch.arange(lay.dur.shape[1], device=h.device)
            weights = (lay.owner[..., None] == index).to(torch.float32)
        else:
            ratio, sigma = self._shape(h, lay.dur)
            middle = lay.begin + 0.5 * lay.dur
            plateau = 0.5 * F.relu(lay.dur - sigma / ratio)
            away = (lay.centre[None, :, None] - middle[:, None, :]).abs() - plateau[:, None, :]
            z = F.relu(away) / sigma[:, None, :]
            weights = torch.exp(-0.5 * z * z) * (z <= TRUNCATE) * lay.dur.clamp(max=1.0)[:, None, :]
            # For a frame inside the phrase the sum is at least the owner weight (see RATIO_MIN);
            # the floor is needed only for frames past the phrase end.
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return weights * lay.inside[..., None]

    def sigma(self, h: Tensor, dur: Tensor, n_tokens: Tensor) -> Tensor:
        """Token σ in frames, ``[B, T]`` (for logging and tests). ``gauss`` mode only."""
        if self.ratio_head is None:
            raise ValueError('upsample="repeat" mode has no σ')
        return self._shape(h, self._layout(dur, n_tokens, 0, 0, 0).dur)[1]

    def weights(
        self,
        h: Tensor,
        dur: Tensor,
        n_tokens: Tensor,
        n_frames_max: int,
        *,
        start: int = 0,
        end: int | None = None,
    ) -> Tensor:
        """Weights ``[B, F', T]`` for frames ``[start, end)``.

        A row for a frame inside the phrase sums to 1; past the phrase end it is zeros. The result
        serves both ``forward(weights=...)`` and ``upsample_values``.
        """
        return self._weights(h, self._layout(dur, n_tokens, n_frames_max, start, end))

    def forward(
        self,
        h: Tensor,
        dur: Tensor,
        n_tokens: Tensor,
        n_frames_max: int,
        *,
        start: int = 0,
        end: int | None = None,
        pause: Tensor | None = None,
        weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``h [B,T,D], dur [B,T] → frames [B,F',D], feats [B,F',P], frame_mask [B,F']``.

        ``dur`` is frames per token, integer or fractional; frame ``f`` belongs to the phrase while
        ``f + 0.5 < Σ dur``. ``start``/``end`` select frames ``[start, end)`` of ``n_frames_max``:
        the result equals a slice of the full one because each frame is computed independently.
        ``pause`` is ``[B, T]``, true for silent tokens (``batch["tok_unit"] < 0``); without it
        the pause feature is zero. ``weights`` is a precomputed ``weights()`` for the same frames.
        """
        lay = self._layout(dur, n_tokens, n_frames_max, start, end)
        if weights is None:
            weights = self._weights(h, lay)
        frames = torch.bmm(weights.to(h.dtype), h)

        # Position features use the hard frame owner: a blurred mix has no "place in token".
        own = lay.dur.gather(1, lay.owner).clamp(min=1e-6)
        since = (lay.centre[None, :] - lay.begin.gather(1, lay.owner)).clamp(min=0.0)
        progress = (since / own).clamp(max=1.0)
        angle = math.pi * progress
        if pause is None:
            silent = torch.zeros_like(progress)
        else:
            silent = (pause > 0).gather(1, lay.owner).to(progress.dtype)
        # Edge proximity in frames, not fractions: bursts and formant transitions are tied to
        # time from the boundary and do not depend on phoneme duration.
        feats = torch.stack(
            [
                progress,
                angle.sin(),
                angle.cos(),
                torch.log1p(own) / LOG_DUR_SCALE,
                silent,
                torch.exp(-since / EDGE_TAU),
                torch.exp(-F.relu(own - since) / EDGE_TAU),
            ],
            dim=-1,
        )
        return frames, apply_mask(feats, lay.inside), lay.inside

    @staticmethod
    def upsample_values(values: Tensor, weights: Tensor) -> Tensor:
        """Token-rate values to frames with the same weights: ``[B,T,C], [B,F',T] → [B,F',C]``."""
        return torch.bmm(weights.to(values.dtype), values)


class FrameDecoder(nn.Module):
    """Frame decoder: only dilated depthwise convolutions and per-frame layers.

    Input is the concatenation ``[frames (enc_dim), feats (POSITION_FEATS), prosody
    (prosody_names)]``, a linear projection to ``dec_dim``, then one ``ConvNeXtBlock`` per value of
    ``cfg.dec_dilations`` and a final per-frame norm. Global context comes from above: from the
    encoder via upsampling and from the control vector ``c`` via each block's AdaLN.

    The condition is first compressed by a shared ``ctrl_dim → dec_cond_dim`` projection. Direct
    AdaLN costs ``2·dec_dim·ctrl_dim`` parameters per block, 0.17M of the decoder's 1.2M for six
    scalars and a speaker; compressing to 16 gives 0.04M. ``dec_cond_dim = 0`` means no
    compression.

    ``cfg.dec_attn_block >= 0``: one ``WindowAttentionBlock`` is inserted after the
    block with that index; the field grows by ``dec_attn_window``.

    The decoder has no dropout: its output feeds the linear envelope and phase heads directly.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dim = cfg.dec_dim
        cond_dim = cfg.dec_cond_dim if cfg.dec_cond_dim > 0 else cfg.ctrl_dim
        self.cond_proj = nn.Linear(cfg.ctrl_dim, cond_dim) if cfg.dec_cond_dim > 0 else None
        self.prosody_names = prosody_names(cfg)
        width = cfg.enc_dim + GaussianUpsampler.POSITION_FEATS + len(self.prosody_names)
        self.inp = nn.Linear(width, dim)
        blocks: list[nn.Module] = []
        for index, dilation in enumerate(cfg.dec_dilations):
            blocks.append(
                ConvNeXtBlock(
                    dim, cfg.dec_kernel, cfg.dec_expansion, dilation=dilation, cond_dim=cond_dim
                )
            )
            if index == cfg.dec_attn_block:
                blocks.append(
                    WindowAttentionBlock(
                        dim, cfg.dec_attn_heads, cfg.dec_attn_window, cond_dim=cond_dim
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.norm = AdaLN(dim)

    @property
    def receptive_field(self) -> int:
        """One-sided field in frames, including the attention window if present."""
        return sum(int(block.receptive_field) for block in self.blocks)

    def forward(
        self, frames: Tensor, feats: Tensor, prosody: Tensor, mask: Tensor | None, c: Tensor
    ) -> Tensor:
        """``frames [B,F,enc_dim], feats [B,F,P], prosody [B,F,Q], mask [B,F], c [B,ctrl_dim]``
        ``→ h_f [B,F,dec_dim]``; zeros on padding.
        """
        cond = c if self.cond_proj is None else self.cond_proj(c)
        x = apply_mask(self.inp(torch.cat([frames, feats, prosody], dim=-1)), mask)
        for block in self.blocks:
            x = block(x, mask, cond)
        return apply_mask(self.norm(x), mask)

    def window(self, start: int, end: int, n_frames: int) -> tuple[int, int]:
        """Input frames ``[lo, hi)`` needed for output frames ``[start, end)`` of ``n_frames``."""
        field = self.receptive_field
        return max(0, start - field), min(n_frames, end + field)

    def decode_range(
        self,
        frames: Tensor,
        feats: Tensor,
        prosody: Tensor,
        mask: Tensor | None,
        c: Tensor,
        start: int,
        end: int,
        *,
        offset: int = 0,
    ) -> Tensor:
        """``h_f [B, end−start, dec_dim]`` for frames ``[start, end)`` without a whole-phrase pass.

        Inputs cover frames ``[offset, offset + L)``: either the whole phrase (``offset = 0``) or a
        window from ``window()``. The excess is cut to ``[start − RF, end + RF)``. The result
        equals a slice of the full pass: zero conv margins at a window edge only distort frames
        within ``RF`` of that edge, which are not in the result; at a phrase edge the window ends
        where the phrase does, with the same margins as the full pass. The caller ensures the
        right edge: inputs must reach ``end + RF`` or the phrase end.
        """
        length = frames.shape[1]
        if not offset <= start <= end <= offset + length:
            raise ValueError(
                f"frames [{start}, {end}) are outside the input [{offset}, {offset + length})"
            )
        field = self.receptive_field
        if offset > max(0, start - field):
            raise ValueError("need receptive_field input frames on the left or the phrase start")
        lo = max(offset, start - field) - offset
        hi = min(offset + length, end + field) - offset
        out = self(
            frames[:, lo:hi],
            feats[:, lo:hi],
            prosody[:, lo:hi],
            None if mask is None else mask[:, lo:hi],
            c,
        )
        return out[:, start - offset - lo : end - offset - lo]
