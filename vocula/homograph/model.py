"""The homograph model in torch: a character-level bidirectional transformer encoder."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .runtime import PAD, Alphabet, ModelConfig, Reader

WEIGHTS_FILE = "model.pt"


class Block(nn.Module):
    """Pre-norm transformer layer: self-attention over the sentence and a feed-forward net."""

    def __init__(self, dim: int, heads: int, ff: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """``x`` ``[B, L, D]``, ``keep`` ``[B, 1, 1, L]`` (``True`` — the key is visible)."""
        b, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        shape = (b, length, self.heads, dim // self.heads)
        q, k, v = (t.reshape(shape).transpose(1, 2) for t in (q, k, v))
        attended = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=keep, dropout_p=self.drop.p if self.training else 0.0
        )
        x = x + self.drop(self.out(attended.transpose(1, 2).reshape(b, length, dim)))
        return x + self.drop(self.ff(self.norm2(x)))


class StressNet(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.chars = nn.Embedding(cfg.vocab, cfg.dim, padding_idx=PAD)
        self.case = nn.Embedding(2, cfg.dim)
        self.position = nn.Embedding(cfg.max_chars, cfg.dim)
        self.blocks = nn.ModuleList(
            Block(cfg.dim, cfg.heads, cfg.ff, cfg.dropout) for _ in range(cfg.layers)
        )
        self.norm = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, 1)

    def forward(self, ids: torch.Tensor, upper: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``ids``, ``upper``, ``mask`` ``[B, L]`` (``True`` — a character) → logits ``[B, L]``."""
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        x = self.chars(ids) + self.case(upper) + self.position(positions)
        keep = mask[:, None, None, :]
        for block in self.blocks:
            x = block(x, keep)
        return self.head(self.norm(x)).squeeze(-1).masked_fill(~mask, 0.0)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        self.cfg.save(directory)
        torch.save(self.state_dict(), directory / WEIGHTS_FILE)

    @classmethod
    def load(cls, directory: str | Path) -> StressNet:
        directory = Path(directory)
        model = cls(ModelConfig.load(directory))
        state = torch.load(directory / WEIGHTS_FILE, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.eval()


class TorchReader(Reader):
    """``Reader`` over a torch model (training-time evaluation)."""

    def __init__(self, model: StressNet, device: str = "cpu") -> None:
        self.model = model
        self.device = device
        self.alphabet = Alphabet(model.cfg.alphabet)

    @torch.inference_mode()
    def logits(self, texts: Sequence[str]) -> list[np.ndarray]:
        was_training = self.model.training
        self.model.eval()
        ids, upper, mask = self.alphabet.batch(texts)
        out = self.model(
            torch.from_numpy(ids).to(self.device),
            torch.from_numpy(upper).to(self.device),
            torch.from_numpy(mask).to(self.device),
        )
        self.model.train(was_training)
        lengths = mask.sum(axis=1)
        rows = out.float().cpu().numpy()
        return [rows[i, : lengths[i]] for i in range(len(texts))]


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
