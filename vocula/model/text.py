"""Phoneme stage of the model: accentor and SMP embedding, phoneme encoder, controls."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import ModelConfig
from ..frontend import articulatory_table
from ..frontend.focus import question_mark
from ..symbols import (
    N_PAUSE_CLASSES,
    N_PUNCT,
    N_SENT_TYPES,
    N_WORD_POS,
    PAD_ID,
)
from ..types import SRC_DICT_FIRST, Utterance
from ..units import build_layout, collate_layouts, pool_units
from .layers import (
    ConformerLiteBlock,
    ConvNeXtBlock,
    TransformerBlock,
    apply_mask,
    length_mask,
    masked_mean,
)

# Score of a nonexistent hypothesis. Finite (not -inf): an all-masked row gives a uniform
# softmax rather than NaN, and the number fits in fp16.
SCORE_MASK = -1.0e4
# Control |z| limit: there was no data beyond ±4σ, and extrapolating a direction gives garbage.
CONTROL_CLIP = 4.0
# Spread of side streams (position, punctuation, sentence type, speaker): half that of the
# phoneme embedding, so phonology dominates the encoder input early in training.
_AUX_STD = 0.5


def _one_hot(index: Tensor, size: int) -> Tensor:
    """One-hot in float32 via comparison with ``arange`` (Equal + Cast in ONNX)."""
    return (index[..., None] == torch.arange(size, device=index.device)).to(torch.float32)


# ============================================================================================
# Accentor
# ============================================================================================


class Accentor(nn.Module):
    """Letter-level sentence encoder: two logits per letter, stress and «е → ё».

    Convolutions see the word and its neighbors (±12 letters by default), the full-attention
    block sees the whole sentence: homographs («зам+ок»/«з+амок») are resolved by context. The
    module is self-contained: it can be pretrained alone, on text only (``hypothesis_scores`` +
    ``accent_loss``).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dim = cfg.acc_dim
        self.embed = nn.Embedding(cfg.n_chars, dim)
        self.convs = nn.ModuleList(
            ConvNeXtBlock(dim, cfg.acc_kernel, cfg.acc_expansion, dropout=cfg.dropout)
            for _ in range(cfg.acc_convnext)
        )
        # FFN width in attention reuses acc_expansion: there is no separate config field.
        self.attns = nn.ModuleList(
            TransformerBlock(dim, cfg.acc_heads, ffn=cfg.acc_expansion, dropout=cfg.dropout)
            for _ in range(cfg.acc_attn)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 2)

    def forward(self, chars: Tensor, n_chars: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``chars [B,C]``, ``n_chars [B]`` → ``h_c [B,C,acc_dim]``, ``s [B,C]``, ``y [B,C]``."""
        mask = length_mask(n_chars, chars.shape[1])
        x = apply_mask(self.embed(chars), mask)
        for conv in self.convs:
            x = conv(x, mask)
        for attn in self.attns:
            x = attn(x, mask)
        h = apply_mask(self.norm(x), mask)
        logits = apply_mask(self.head(h), mask)
        return h, logits[..., 0], logits[..., 1]


def hypothesis_scores(
    s: Tensor, y: Tensor, cand_char: Tensor, cand_yo: Tensor, n_cand: Tensor
) -> Tensor:
    """Hypothesis scores ``[B,W,K]``: ``s[cand_char] + cand_yo·y[cand_char]``.

    A hypothesis without a stressed letter (``cand_char = -1`` for a clitic-only word) scores 0;
    columns ``k >= n_cand`` get ``SCORE_MASK``. A word with ``n_cand == 0`` has its whole row
    masked.
    """
    batch, n_words, n_hyp = cand_char.shape
    index = cand_char.clamp(min=0).flatten(1)
    score = s.gather(1, index) + cand_yo.flatten(1).to(s.dtype) * y.gather(1, index)
    score = score.view(batch, n_words, n_hyp).masked_fill(cand_char < 0, 0.0)
    valid = torch.arange(n_hyp, device=n_cand.device) < n_cand[..., None]
    return score.masked_fill(~valid, SCORE_MASK)


def hypothesis_probs(
    scores: Tensor,
    label: Tensor,
    given: Tensor,
    n_cand: Tensor,
    *,
    hard: bool | Tensor = False,
) -> Tensor:
    """Hypothesis probabilities ``P [B,W,K]``; each row sums to 1.

    ``given`` → one-hot(``label``); otherwise softmax of scores. ``hard`` (a shared flag or
    per-phrase ``bool [B]``) replaces softmax with one-hot(argmax) carrying the softmax gradient
    (straight-through). Words with nothing to choose (``n_cand <= 1``, padding included) get
    one-hot(0).
    """
    n_hyp = scores.shape[-1]
    soft = torch.softmax(scores.float(), dim=-1)
    probs = soft
    if isinstance(hard, Tensor) or hard:
        # (soft − soft.detach()) is exactly zero, so the value is exactly one-hot,
        # while the gradient flows as for soft.
        straight = _one_hot(soft.argmax(dim=-1), n_hyp) + (soft - soft.detach())
        probs = straight
        if isinstance(hard, Tensor):
            probs = torch.where(hard.bool()[:, None, None], straight, soft)
    given, choice = given.bool(), n_cand > 1
    index = torch.where(given & choice, label, torch.zeros_like(label)).clamp(0, n_hyp - 1)
    return torch.where((given | ~choice)[..., None], _one_hot(index, n_hyp), probs)


def accent_loss(scores: Tensor, label: Tensor, n_cand: Tensor) -> tuple[Tensor, Tensor]:
    """Accentor cross-entropy and accuracy (for logging) over words with a label and a choice.

    Counts words with ``0 <= label < n_cand`` and ``n_cand >= 2``. Unreliable labels
    (``SRC_DICT_FIRST``) are not in the batch: ``build_text_batch`` replaces them with -1.
    ``given`` is deliberately not passed: under stress dropout ``given`` is cleared, while the
    label stays the target. With no eligible words the loss is a zero with a graph, accuracy 1.

    Computed with masks, without ``bool(valid.any())`` or indexing ``scores[valid]``: both would
    sync with the device every step. The value matches indexing up to summation rounding.
    """
    valid = (label >= 0) & (n_cand >= 2) & (label < n_cand)
    weight = valid.float()
    count = weight.sum()
    denom = count.clamp(min=1.0)
    n_hyp = scores.shape[-1]
    # unlabeled words get zero logits and target 0: a finite CE that is then zeroed
    logits = torch.where(valid[..., None], scores.float(), 0.0)
    target = torch.where(valid, label, torch.zeros_like(label)).clamp(0, n_hyp - 1)
    each = F.cross_entropy(logits.reshape(-1, n_hyp), target.reshape(-1), reduction="none")
    loss = (each.view_as(weight) * weight).sum() / denom
    hits = ((logits.argmax(dim=-1) == target).float() * weight).sum() / denom
    accuracy = torch.where(count > 0, hits, torch.ones_like(hits))
    return loss, accuracy


# ============================================================================================
# SMP embedding
# ============================================================================================


# Phrase length in words → bucket: 0 words (empty padding row) → 0, then 1, 2, 3, 4, 5–6, 7–9,
# 10–14, 15 and more. A table rather than bucketize, so the ONNX graph is a plain Gather.
_LENGTH_EDGES: tuple[int, ...] = (1, 2, 3, 4, 5, 7, 10, 15)
_LENGTH_CAP = 15
N_LENGTH_BUCKETS = len(_LENGTH_EDGES) + 1


def _length_table() -> Tensor:
    words = torch.arange(_LENGTH_CAP + 1)
    edges = torch.tensor(_LENGTH_EDGES)
    return (words[:, None] >= edges[None, :]).sum(dim=1)


class SMPEmbedding(nn.Module):
    """Encoder input: phonology averaged over stress hypotheses, plus context streams.

    ``x[t] = Σ_k P[word[t],k]·T[var_ids[t,k]] + (Σ_k P·var_stress[t,k])·e_stress + …``, where
    ``T = E + A·W_art`` is the "symbol embedding + articulatory feature projection" table.
    The sum over hypotheses is computed as ``M·T``, ``M[t,v] = Σ_k P[t,k]·[var_ids[t,k] = v]``:
    it needs ``B·T·V`` memory instead of ``B·T·K·D``. With one-hot ``P`` the row of ``M`` is
    one-hot and the product exactly selects a row of ``T``: the stress-marked path is
    bit-identical to the ``smp="off"`` path.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dim = cfg.enc_dim
        self.smp = cfg.smp != "off"
        self.tokens = nn.Embedding(cfg.vocab_size, dim)
        self.e_stress = nn.Parameter(torch.randn(dim))
        self.art_proj: nn.Linear | None = None
        if cfg.art_features:
            # the model table is a prefix of the shared one: rows and columns of its
            # languages (cfg.languages)
            full = articulatory_table()
            table = torch.from_numpy(full[: cfg.vocab_size, : cfg.n_art].copy())
            if tuple(table.shape) != (cfg.vocab_size, cfg.n_art):
                raise ValueError("the articulatory table does not match the config")
            # Not in state_dict: the table is part of the frontend, versioned by its fingerprint.
            self.register_buffer("art", table, persistent=False)
            self.art_proj = nn.Linear(cfg.n_art, dim, bias=False)
        self.word_pos = nn.Embedding(N_WORD_POS, dim)
        self.punct_prev = nn.Embedding(N_PUNCT, dim)
        self.punct_next = nn.Embedding(N_PUNCT, dim)
        self.sent_type = nn.Embedding(N_SENT_TYPES, dim)
        self.speaker = nn.Embedding(cfg.n_speakers, dim)
        streams = [self.word_pos, self.punct_prev, self.punct_next, self.sent_type, self.speaker]
        # class 0 is "unknown" (synthesis; "no pause" is class 1) and adds nothing.
        self.pause_class: nn.Embedding | None = None
        if cfg.pause_classes:
            self.pause_class = nn.Embedding(N_PAUSE_CLASSES, dim, padding_idx=0)
            streams.append(self.pause_class)
        for stream in streams:
            nn.init.normal_(stream.weight, std=_AUX_STD)
        if self.pause_class is not None:
            with torch.no_grad():
                self.pause_class.weight[0].zero_()
        # phrase length: bucket by word count; zero init, so the model starts as without it
        self.phrase_length: nn.Embedding | None = None
        if cfg.phrase_length:
            self.phrase_length = nn.Embedding(N_LENGTH_BUCKETS, dim)
            nn.init.zeros_(self.phrase_length.weight)
            self.register_buffer("length_bucket", _length_table(), persistent=False)
        # Per-word accentor context → encoder. An MLP rather than a linear layer: it sounds
        # better. The last layer is zero: initially the encoder input ignores the accentor.
        self.context: nn.Sequential | None = None
        if self.smp and cfg.acc_to_encoder:
            self.context = nn.Sequential(
                nn.Linear(cfg.acc_dim, cfg.acc_dim), nn.GELU(), nn.Linear(cfg.acc_dim, dim)
            )
            nn.init.zeros_(self.context[2].weight)
            nn.init.zeros_(self.context[2].bias)

    def table(self) -> Tensor:
        """Symbol table ``[V, enc_dim]``: embedding + articulatory feature projection."""
        weight = self.tokens.weight
        return weight if self.art_proj is None else weight + self.art_proj(self.art)

    def phonology(self, batch: dict[str, Tensor], P: Tensor | None) -> tuple[Tensor, Tensor]:
        """Phonological part of the input and expected stress: ``([B,T,enc_dim], [B,T])``.

        ``P is None`` or ``smp="off"``: the reference hypothesis, ``T[ids] + stress·e_stress``.
        """
        table = self.table()
        if P is None or not self.smp:
            stress = batch["stress"].to(table.dtype)
            return F.embedding(batch["ids"], table) + stress[..., None] * self.e_stress, stress
        word, var_ids = batch["word"], batch["var_ids"]
        n_hyp = var_ids.shape[-1]
        # Word probabilities go to each of its tokens; tokens outside words know one
        # "hypothesis" 0.
        probs = P.gather(1, word.clamp(min=0)[..., None].expand(-1, -1, n_hyp))
        probs = torch.where((word >= 0)[..., None], probs, _one_hot(torch.zeros_like(word), n_hyp))
        mix = probs.new_zeros(*var_ids.shape[:2], table.shape[0]).scatter_add(2, var_ids, probs)
        stress = (probs * batch["var_stress"].to(probs.dtype)).sum(dim=-1)
        return mix.to(table.dtype) @ table + stress[..., None] * self.e_stress, stress

    def forward(
        self,
        batch: dict[str, Tensor],
        P: Tensor | None = None,
        h_c: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """``batch`` (keys ``BATCH_TEXT_KEYS``), ``P [B,W,K]``, ``h_c [B,C,acc_dim]`` →
        ``(x [B,T,enc_dim], stress_exp [B,T])``; the planner needs
        ``stress_exp = Σ_k P·var_stress``.
        """
        x, stress = self.phonology(batch, P)
        x = x + self.word_pos(batch["word_pos"])
        x = x + self.punct_prev(batch["punct_prev"]) + self.punct_next(batch["punct_next"])
        voice = self.speaker(batch["speaker"])
        x = x + (self.sent_type(batch["sent_type"]) + voice)[:, None]
        if self.pause_class is not None:
            x = x + self.pause_class(batch["pause_class"])
        if self.phrase_length is not None:
            bucket = self.length_bucket[batch["n_words"].clamp(0, _LENGTH_CAP)]
            x = x + self.phrase_length(bucket)[:, None]
        if self.context is not None:
            if h_c is None:
                raise ValueError(
                    "the model is built with acc_to_encoder: accentor states h_c are required"
                )
            word = batch["word"]
            # Mean of the word's letter states (clitics included) → MLP → each phoneme of it.
            pooled = pool_units(h_c, batch["char_word"], batch["n_cand"].shape[1])
            per_word = self.context(pooled)
            index = word.clamp(min=0)[..., None].expand(-1, -1, per_word.shape[-1])
            x = x + apply_mask(per_word.gather(1, index), word >= 0)
        mask = length_mask(batch["n_tokens"], x.shape[1])
        return apply_mask(x, mask), stress.masked_fill(~mask, 0.0)


# ============================================================================================
# Phoneme encoder
# ============================================================================================


class PhonemeEncoder(nn.Module):
    """ConvNeXt blocks + conformer-lite; the whole stack runs ``enc_passes`` times, sharing weights.

    Shared weights give a depth of 8 blocks for the price of 4. Each pass has its own input
    shift and output LayerNorm: the shift tells the blocks the pass index, and the norm brings
    the next pass's input to the same scale as the first. The last pass's norm is the final one.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dim = cfg.enc_dim
        blocks: list[nn.Module] = [
            ConvNeXtBlock(dim, cfg.enc_kernel, cfg.enc_expansion, dropout=cfg.dropout)
            for _ in range(cfg.enc_convnext)
        ]
        blocks += [
            ConformerLiteBlock(
                dim, cfg.enc_heads, cfg.enc_window, cfg.enc_conv_kernel, cfg.enc_ffn, cfg.dropout
            )
            for _ in range(cfg.enc_conformer)
        ]
        self.blocks = nn.ModuleList(blocks)
        self.pass_shift = nn.Parameter(torch.zeros(cfg.enc_passes, dim))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(cfg.enc_passes))

    def forward(self, x: Tensor, mask: Tensor | None) -> Tensor:
        """``x [B,T,enc_dim]``, ``mask bool [B,T]`` → ``h [B,T,enc_dim]``."""
        for shift, norm in zip(self.pass_shift, self.norms, strict=True):
            x = apply_mask(x + shift, mask)
            for block in self.blocks:
                x = block(x, mask)
            x = apply_mask(norm(x), mask)
        return x


# ============================================================================================
# Phrase controls
# ============================================================================================


class Controls(nn.Module):
    """Six phrase scalars → condition vector ``c`` for AdaLN; plus a text-based prediction head.

    Control ``i`` with (z-normalized) value ``v`` gives ``v·direction[i] + bias[i]``, and without
    a value the learned vector ``absent[i]``. The sum over controls plus the speaker embedding
    goes through a small residual MLP: the linear dependence on ``v`` is preserved, so manually
    editing a control acts monotonically.

    ``ctrl_enabled=False``: ``embed`` returns only the speaker vector, ``predict`` zeros,
    and the module has no control parameters.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        dim = cfg.ctrl_dim
        self.enabled = cfg.ctrl_enabled
        self.n_controls = cfg.n_controls
        self.drop_p = cfg.ctrl_drop
        self.speaker = nn.Embedding(cfg.n_speakers, dim)
        if self.enabled:
            self.direction = nn.Parameter(torch.randn(cfg.n_controls, dim) * _AUX_STD)
            self.bias = nn.Parameter(torch.zeros(cfg.n_controls, dim))
            # Zero = bias: "no value" starts as "mean value" (z = 0).
            self.absent = nn.Parameter(torch.zeros(cfg.n_controls, dim))
            self.mix = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            self.head = nn.Sequential(
                nn.Linear(cfg.enc_dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, cfg.n_controls)
            )

    def sample_drop(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Training dropout mask ``bool [B, n_controls]`` (``cfg.ctrl_drop``).

        With probability ``p`` a phrase drops all controls at once, otherwise each independently
        with ``p``. Without the first case a phrase with no controls at all (``controls=None`` at
        synthesis) would be almost unseen: six independent drops have probability ``p⁶``.
        """
        draw = torch.rand(batch_size, self.n_controls + 1, generator=generator) < self.drop_p
        return (draw[:, 1:] | draw[:, :1]).to(device)

    def embed(
        self,
        controls: Tensor | None,
        speaker: Tensor,
        *,
        drop: Tensor | None = None,
    ) -> Tensor:
        """``controls [B,n] | None``, ``speaker [B]``, ``drop bool [B,n] | None`` → ``c [B,D]``.

        ``controls=None``: no control has a value; ``drop[b,i]``: one control has none.
        """
        c = self.speaker(speaker)
        if not self.enabled:
            return c
        if controls is None:
            each = self.absent.expand(speaker.shape[0], -1, -1)
        else:
            value = controls.to(c.dtype).clamp(-CONTROL_CLIP, CONTROL_CLIP)
            each = value[..., None] * self.direction + self.bias
            if drop is not None:
                each = torch.where(drop[..., None], self.absent, each)
        z = c + each.sum(dim=1)
        return z + self.mix(z)

    def predict(self, h: Tensor, mask: Tensor | None) -> Tensor:
        """Controls from text: phrase mean of ``h [B,T,enc_dim]`` → MLP → ``[B,n]``."""
        if not self.enabled:
            return h.new_zeros(h.shape[0], self.n_controls)
        return self.head(masked_mean(h, mask))


# ============================================================================================
# Batch assembly
# ============================================================================================

# Padding (types.py): tokens are PAD_ID, indices -1, everything else 0. A padding word's label
# (built by build_text_batch) is also -1, so it stays out of the loss even if n_cand is ignored.
_TOKEN_FILL: dict[str, int] = {
    "ids": PAD_ID,
    "stress": 0,
    "word": -1,
    "syll": -1,
    "nucleus": 0,
    "word_pos": 0,
    "punct_prev": 0,
    "punct_next": 0,
    "pause_class": 0,
    "var_ids": PAD_ID,
    "var_stress": 0,
}
_WORD_FILL: dict[str, int] = {"n_cand": 0, "given": 0, "cand_char": -1, "cand_yo": 0}
_CHAR_FILL: dict[str, int] = {"chars": 0, "char_word": -1}


def _pad(arrays: Sequence[np.ndarray], fill: int) -> Tensor:
    """Stack arrays ``[L_b, ...]`` into ``long [B, max(L_b, 1), ...]`` padded with ``fill``."""
    size = max(1, *(int(a.shape[0]) for a in arrays))
    out = np.full((len(arrays), size, *np.shape(arrays[0])[1:]), fill, dtype=np.int64)
    for row, array in enumerate(arrays):  # copy in numpy, one tensor at the end
        out[row, : len(array)] = array
    return torch.from_numpy(out)


def build_text_batch(
    utts: Sequence[Utterance],
    speaker: Sequence[int] | None = None,
    kind: str = "syllable",
    *,
    focus: bool = False,
) -> dict[str, Tensor]:
    """Collate frontend outputs into a batch with keys ``BATCH_TEXT_KEYS`` (CPU tensors).

    The single place where the text part is batched: both ``vocula.data`` and inference call it,
    so padding is identical in training and synthesis. ``kind`` is the prosody unit type
    (``ModelConfig.plan_unit``), ``speaker`` the speaker indices (default 0).

    ``label`` in the batch is a verified label only: for a homograph where the frontend took the
    dictionary's first reading (``SRC_DICT_FIRST``, ``given=0``) it is replaced with -1. The model
    does not see it anyway (``given=0``), and a dictionary guess must not enter the accentor's
    loss and accuracy.

    ``focus=True`` finds the word that carries the tone of each question (synthesis with
    ``model.question_focus`` or ``question_word``); otherwise ``focus`` is -1.
    """
    if not utts:
        raise ValueError("empty batch")
    if len({int(utt.var_ids.shape[1]) for utt in utts}) != 1:
        raise ValueError("phrases have different hypothesis counts K (max_cand at encode)")
    if speaker is None:
        speaker = [0] * len(utts)
    if len(speaker) != len(utts):
        raise ValueError("speaker and utts differ in length")
    fills = _TOKEN_FILL | _WORD_FILL | _CHAR_FILL
    batch = {key: _pad([getattr(utt, key) for utt in utts], fill) for key, fill in fills.items()}
    labels = [np.where(utt.label_source == SRC_DICT_FIRST, -1, utt.label) for utt in utts]
    batch["label"] = _pad(labels, -1)
    batch["given"] = batch["given"].bool()
    batch["n_tokens"] = torch.tensor([len(utt) for utt in utts], dtype=torch.long)
    batch["n_words"] = torch.tensor([utt.n_words for utt in utts], dtype=torch.long)
    batch["n_chars"] = torch.tensor([int(utt.chars.shape[0]) for utt in utts], dtype=torch.long)
    batch["sent_type"] = torch.tensor([int(utt.sent_type) for utt in utts], dtype=torch.long)
    words = [question_mark(utt) if focus else -1 for utt in utts]
    batch["focus"] = torch.tensor(words, dtype=torch.long)
    batch["speaker"] = torch.tensor([int(index) for index in speaker], dtype=torch.long)
    batch |= collate_layouts([build_layout(utt, kind) for utt in utts])
    return batch
