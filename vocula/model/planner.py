"""Prosody planner at the unit rate: syllables or phonemes."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import ModelConfig
from ..symbols import N_PUNCT
from ..types import (
    Y_DIM,
    Y_ENERGY,
    Y_F0_A,
    Y_F0_B,
    Y_F0_C,
    Y_LOGDUR,
    Y_PAUSE_AFTER,
    Y_PAUSE_BEFORE,
    Stats,
)
from ..units import pool_units, unit_valid
from .layers import TransformerBlock, apply_mask, length_mask, sinusoidal_embedding

# Unit features: nucleus stress, phoneme count, position in word, first/last in word,
# position in phrase.
N_UNIT_FEATURES = 6
TIME_DIM = 32  # sinusoidal embedding of flow time
TOKEN_DIM = 64  # width of the shared token-rate head trunk (shares and "micro")
# Loss weight of F0 points of an unvoiced nucleus. The target there is the interpolated
# contour, and the F0 spline passes through the points of all units; without a small weight
# the head would output garbage there (unreliable F0 frames get weight 0.1).
UNVOICED_F0_WEIGHT = 0.1
# Fewer than three voiced units (9 points): nothing to compute the phrase F0 spread from.
MIN_SPREAD_POINTS = 9
# Initial creak and jitter logit: sigmoid(-3) ≈ 0.05, an almost pure pulse train, but the
# gradient is still nonzero.
EXCITATION_LOGIT_INIT = -3.0

_F0 = (Y_F0_A, Y_F0_B, Y_F0_C)
_GROUPS: dict[str, tuple[int, ...]] = {
    "dur": (Y_LOGDUR,),
    "f0": _F0,
    "energy": (Y_ENERGY,),
    "pause": (Y_PAUSE_AFTER, Y_PAUSE_BEFORE),
}


def _mlp(inp: int, hidden: int, layers: int, out: int) -> nn.Sequential:
    """``layers`` hidden layers of width ``hidden`` and a zero-initialized linear output."""
    mods: list[nn.Module] = []
    for _ in range(layers):
        mods += [nn.Linear(inp, hidden), nn.GELU()]
        inp = hidden
    last = nn.Linear(inp, out)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*mods, last)


def host_to(value: Tensor, device: torch.device | str) -> Tensor:
    """Move random numbers drawn by the step's CPU generator to ``device``.

    On CUDA the copy goes from pinned memory with ``non_blocking=True``: a plain ``.to(cuda)``
    from pageable memory waits for the stream queue to drain and stalls the pipeline on every
    call. The pinned buffer comes from torch's caching allocator, which does not hand it out
    again until the copy finishes. The numbers are the same; only the copy method changes.
    """
    target = torch.device(device)
    if target.type != "cuda" or value.device.type != "cpu":
        return value.to(target)
    return value.pin_memory().to(target, non_blocking=True)


def _noise(like: Tensor, generator: torch.Generator | None) -> Tensor:
    """Gaussian noise shaped ``like [B,U,D]``, independent of padding along ``U``.

    Numbers are drawn in ``(u, d, b)`` order: unit ``u`` of phrase ``b`` gets the same value for
    any ``U``. The request length is rounded up to 16: the CPU generator produces normal numbers
    in blocks of 16 and recomputes the last block for an incomplete tail.
    """
    n_batch, n_units, dim = like.shape
    device = generator.device if generator is not None else like.device
    total = n_units * dim * n_batch
    flat = torch.randn(-(-total // 16) * 16, generator=generator, device=device)[:total]
    flat = host_to(flat, like.device)
    return flat.view(n_units, dim, n_batch).permute(2, 0, 1).to(like.dtype)


def counter_noise(seeds: Tensor, n_units: int, dim: int = Y_DIM) -> Tensor:
    """Standard normal noise ``[B, n_units, dim]`` from phrase seeds ``long [B]``.

    The renderer's counter-based generator (stream ``STREAM_PLANNER`` = 3), Box–Muller over
    indices ``2·(u·dim + d)``: the same numbers as ``vocula.export.runtime.planner_noise``. No
    state, no ``torch.Generator``, no host sync: the noise is computed on the seeds' device (fit
    for CUDA graph capture) and does not depend on padding along ``U`` or on batch neighbors.
    Log and cosine are in float64, as in numpy; MPS lacks float64, so there it runs on CPU.
    """
    from .renderer import _MASK32, _hash32

    target = seeds.device
    device = torch.device("cpu") if target.type == "mps" else target
    seeds = seeds.to(device=device, dtype=torch.long).reshape(-1, 1)
    key = _hash32((seeds * 4 + 3) & _MASK32)  # [B,1]
    index = 2 * torch.arange(n_units * dim, device=device, dtype=torch.long)[None, :]
    first = ((_hash32((index + key) & _MASK32) >> 8) + 1).double() * 2.0**-24
    second = (_hash32((index + 1 + key) & _MASK32) >> 8).double() * 2.0**-24
    normal = torch.sqrt(-2.0 * torch.log(first)) * torch.cos(2.0 * torch.pi * second)
    return normal.float().reshape(-1, n_units, dim).to(target)


def scaled(temperature: float | Tensor, noise: Tensor) -> Tensor:
    """``temperature · noise``: a number or a ``[B]`` tensor (per-phrase)."""
    if isinstance(temperature, Tensor):
        scale = temperature.to(device=noise.device, dtype=noise.dtype)
        if scale.ndim == 1:
            scale = scale[:, None, None]
        return scale * noise
    return temperature * noise


def _times(n_batch: int, device: torch.device, generator: torch.Generator | None) -> Tensor:
    """Flow times ``[B]``: uniform on [0, 1), one from each B-th slice of the interval.

    Why uniform rather than logit-normal (SD3): the 4-step Euler sampler always evaluates the
    field at t = 0, where it equals "conditional mean minus noise" and sets half the trajectory,
    and ``refine`` starts from any t0 up to 1. Logit-normal barely shows the net either end.
    The target is 7-dimensional; the "hard middle" it was introduced for in images is absent.
    Stratifying over the batch is a free reduction of loss variance.
    """
    where = generator.device if generator is not None else device
    slot = torch.randperm(n_batch, generator=generator, device=where)
    jitter = torch.rand(n_batch, generator=generator, device=where)
    return host_to((slot + jitter) / n_batch, device)


def _masked_std(value: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Masked std over rows of ``[B,N]`` and the number of counted points."""
    count = mask.sum(dim=1)
    safe = count.clamp(min=1.0)
    mean = (value * mask).sum(dim=1) / safe
    var = ((value - mean[:, None]).square() * mask).sum(dim=1) / safe
    return (var + 1e-8).sqrt(), count


def _group_logs(error: Tensor, weight: Tensor) -> dict[str, Tensor]:
    """Weighted error per component group (duration, F0, energy, pauses)."""
    out: dict[str, Tensor] = {}
    for name, dims in _GROUPS.items():
        index = list(dims)
        total = weight[..., index].sum().clamp(min=1e-8)
        out[f"plan_{name}"] = (error[..., index].sum() / total).detach()
    return out


class Planner(nn.Module):
    """Unit condition ``g``, unit-vector head (CFM or regression) and token heads."""

    def __init__(self, cfg: ModelConfig, stats: Stats) -> None:
        super().__init__()
        if cfg.cfm_layers < 1 or cfg.cfm_steps < 1 or cfg.cfm_context < 0:
            raise ValueError("cfm_layers and cfm_steps must be >= 1, cfm_context >= 0")
        self.kind = cfg.plan_unit
        self.generative = cfg.plan_head == "cfm"
        self.stats = stats  # only for log units (semitones)
        self.steps = cfg.cfm_steps
        self.context = cfg.cfm_context if self.generative else 0
        self.f0_residual_st = cfg.f0_residual_st
        dim = cfg.plan_dim

        self.inp = nn.Linear(2 * cfg.enc_dim + N_UNIT_FEATURES, dim)
        self.punct = nn.Embedding(N_PUNCT, dim)
        nn.init.normal_(self.punct.weight, std=0.5)  # same order of magnitude as self.inp output
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, cfg.plan_heads, dropout=cfg.dropout, cond_dim=cfg.ctrl_dim)
            for _ in range(cfg.plan_blocks)
        )
        self.norm = nn.LayerNorm(dim)

        width = dim + (Y_DIM * (2 * self.context + 1) + TIME_DIM if self.generative else 0)
        self.head = _mlp(width, cfg.cfm_hidden, cfg.cfm_layers, Y_DIM)

        # Shared token-rate head trunk: phoneme state + its unit's condition.
        self.tok_h = nn.Linear(cfg.enc_dim, TOKEN_DIM)
        self.tok_g = nn.Linear(dim, TOKEN_DIM, bias=False)
        self.share_out = nn.Linear(TOKEN_DIM, 1) if self.kind == "syllable" else None
        # channels: F0 residual, creak logit, jitter logit and, with ``noise_am``,
        # noise AM depth logit; without the option the shape is unchanged and old checkpoints load
        self.micro_channels = 4 if cfg.noise_am else 3
        self.micro_out = nn.Linear(TOKEN_DIM, self.micro_channels)
        # Start: no F0 residual, creak, jitter and noise AM almost off; the renderer starts from
        # a pure pulse train, so early spectral losses do not train the filter on creaky
        # excitation.
        nn.init.zeros_(self.micro_out.weight)
        with torch.no_grad():
            self.micro_out.bias.copy_(
                torch.tensor([0.0] + [EXCITATION_LOGIT_INIT] * (self.micro_channels - 1))
            )

    # ----------------------------------------------------------------------------------------
    # unit condition
    # ----------------------------------------------------------------------------------------

    def _unit_features(self, stress_exp: Tensor, batch: dict[str, Tensor], valid: Tensor) -> Tensor:
        """Unit features ``[B,U,N_UNIT_FEATURES]``; zeros on padding."""
        n_max = valid.shape[1]
        index = torch.arange(n_max, device=valid.device)
        count = (batch["tok_unit"].unsqueeze(-1) == index).sum(dim=1)
        # A unit outside words (filler, <unk>) is its own word.
        word = torch.where(batch["unit_word"] >= 0, batch["unit_word"], -2 - index)
        # [B,U,U] comparison instead of cummax: U is in the tens, and in ONNX it is plain
        # Equal and ReduceSum.
        same = (word.unsqueeze(2) == word.unsqueeze(1)) & valid.unsqueeze(2) & valid.unsqueeze(1)
        size = same.sum(dim=2)
        before = (same & (index[None, :] < index[:, None])).sum(dim=2)
        last = (batch["n_units"] - 1).clamp(min=1).unsqueeze(1)
        features = torch.stack(
            [
                stress_exp.gather(1, batch["unit_nucleus"].clamp(min=0)).float(),
                count.clamp(max=8) / 4.0,
                before / (size - 1).clamp(min=1),
                (before == 0).float(),
                (before == size - 1).float(),
                index / last,
            ],
            dim=-1,
        )
        return apply_mask(features, valid)

    def condition(
        self, h: Tensor, stress_exp: Tensor, batch: dict[str, Tensor], c: Tensor | None
    ) -> Tensor:
        """``h [B,T,enc_dim]``, ``stress_exp [B,T]``, ``c [B,ctrl_dim]`` → ``g [B,U,plan_dim]``.

        Unit input: mean ``h`` over its tokens, the nucleus state (the vowel carries stress and
        quality, which consonants blur in a syllable average), features and the punctuation
        right of the nucleus. Reads ``tok_unit, unit_nucleus, unit_word, n_units, punct_next``.
        """
        nucleus = batch["unit_nucleus"].clamp(min=0)
        n_max = nucleus.shape[1]
        valid = unit_valid(batch["n_units"], n_max)
        pooled = pool_units(h, batch["tok_unit"], n_max)
        core = h.gather(1, nucleus.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        features = self._unit_features(stress_exp, batch, valid).to(h.dtype)
        x = self.inp(torch.cat([pooled, core, features], dim=-1))
        x = apply_mask(x + self.punct(batch["punct_next"].gather(1, nucleus)), valid)
        for block in self.blocks:
            x = block(x, valid, c)
        return apply_mask(self.norm(x), valid)

    # ----------------------------------------------------------------------------------------
    # unit vector head
    # ----------------------------------------------------------------------------------------

    def velocity(self, x: Tensor, t: Tensor, g: Tensor, valid: Tensor) -> Tensor:
        """CFM velocity field: ``x [B,U,7]``, ``t [B]``, ``g [B,U,D]`` → ``v [B,U,7]`` (float32)."""
        n_units = x.shape[1]
        x = apply_mask(x, valid)
        if self.context:
            # no neighbors past the phrase edge: zeros, as on padding, so batching changes nothing
            padded = F.pad(x, (0, 0, self.context, self.context))
            x = torch.cat([padded[:, i : i + n_units] for i in range(2 * self.context + 1)], dim=-1)
        time = sinusoidal_embedding(t, TIME_DIM, scale=1000.0)[:, None, :].expand(-1, n_units, -1)
        out = self.head(torch.cat([x.to(g.dtype), time.to(g.dtype), g], dim=-1))
        return apply_mask(out.float(), valid)

    @staticmethod
    def _loss_weight(unit_mask: Tensor, valid: Tensor) -> Tensor:
        weight = unit_mask.float()
        soft = torch.zeros(Y_DIM, device=weight.device)
        soft[list(_F0)] = UNVOICED_F0_WEIGHT
        return torch.maximum(weight, soft) * valid.unsqueeze(-1)

    def loss(
        self,
        g: Tensor,
        unit_y: Tensor,
        unit_mask: Tensor,
        n_units: Tensor,
        *,
        generator: torch.Generator | None = None,
        spread_weight: float = 2.0,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Head loss and logs (detached).

        CFM: ``x_t = (1−t)·x0 + t·y``, target ``v = y − x0``, MSE weighted per component by
        ``unit_mask`` (F0 points of an unvoiced nucleus with ``UNVOICED_F0_WEIGHT``); one ``t`` per
        phrase. Every counted component weighs the same (sum / sum of weights): the rare
        ``Y_PAUSE_BEFORE`` is not inflated to the weight of a whole group.
        Regression: the same weighted L1 plus ``spread_weight``·|std F0 of prediction − std F0 of
        recording| per phrase. The term is already inside ``loss``; ``logs`` has it for monitoring.
        """
        y = unit_y.float()
        valid = unit_valid(n_units, y.shape[1])
        weight = self._loss_weight(unit_mask, valid)
        total = weight.sum().clamp(min=1e-8)
        if self.generative:
            # t before noise: the noise draws more numbers from the generator the wider the padding
            t = _times(y.shape[0], y.device, generator)
            noise = _noise(y, generator)
            tt = t[:, None, None]
            v = self.velocity((1.0 - tt) * noise + tt * y, t, g, valid)
            error = (v - (y - noise)).square() * weight
            return error.sum() / total, _group_logs(error, weight)

        pred = self.head(g).float()
        error = (pred - y).abs() * weight
        l1 = error.sum() / total
        voiced = ((unit_mask[..., list(_F0)] > 0.5) & valid.unsqueeze(-1)).flatten(1).float()
        spread_pred, count = _masked_std(pred[..., list(_F0)].flatten(1), voiced)
        spread_true, _ = _masked_std(y[..., list(_F0)].flatten(1), voiced)
        enough = (count >= MIN_SPREAD_POINTS).float()
        n_enough = enough.sum().clamp(min=1.0)
        spread = ((spread_pred - spread_true).abs() * enough).sum() / n_enough
        logs = _group_logs(error, weight)
        logs["plan_l1"] = l1.detach()
        logs["plan_f0_st"] = logs["plan_f0"] * self.stats.f0_scale_st
        logs["pitch_spread"] = spread.detach()
        ratio = spread_pred / spread_true.clamp(min=1e-3)
        logs["pitch_spread_ratio"] = ((ratio * enough).sum() / n_enough).detach()
        return l1 + spread_weight * spread, logs

    @staticmethod
    def _fixed(valid: Tensor, known_mask: Tensor | None) -> Tensor:
        """``bool [B,U,7]``: components that are not generated.

        Besides those given externally, this is ``Y_PAUSE_BEFORE`` of non-first units: in the
        data it is always 0 without loss, and the untrained head output would push the velocity
        field input out of distribution.
        """
        n_units = valid.shape[1]
        device = valid.device
        later = torch.arange(n_units, device=device)[None, :, None] > 0
        fixed = later & (torch.arange(Y_DIM, device=device) == Y_PAUSE_BEFORE)
        fixed = fixed.expand(valid.shape[0], -1, -1)
        return fixed if known_mask is None else fixed | (known_mask > 0)

    def _integrate(
        self,
        g: Tensor,
        x: Tensor,
        noise: Tensor,
        t: Tensor,
        steps: int | None,
        valid: Tensor,
        value: Tensor,
        fixed: Tensor,
        guide: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Euler from ``t [B]`` to 1. Known components are reset to their interpolant
        ``(1−t)·noise + t·value`` at every step, so the net sees them as in training."""
        steps = self.steps if steps is None else steps
        if steps < 1:
            raise ValueError("steps must be >= 1")
        dt = (1.0 - t) / steps
        for _ in range(steps):
            tt = t[:, None, None]
            x = torch.where(fixed, (1.0 - tt) * noise + tt * value, x)
            if guide is None:
                v = self.velocity(x, t, g, valid)
            else:  # both fields in one pass
                both = [
                    torch.cat([a, b]) for a, b in ((x, x), (t, t), (guide[0], g), (valid, valid))
                ]
                v0, v = self.velocity(*both).chunk(2)
                v = torch.lerp(v0, v, guide[1])
            x = x + dt[:, None, None] * v
            t = t + dt
        return apply_mask(torch.where(fixed, value, x), valid)

    def sample(
        self,
        g: Tensor,
        n_units: Tensor,
        *,
        temperature: float | Tensor = 0.0,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        known: Tensor | None = None,
        known_mask: Tensor | None = None,
        noise: Tensor | None = None,
        guide: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """Unit vectors ``[B,U,7]`` (float32, zeros on padding).

        CFM: Euler in ``steps`` (default ``cfg.cfm_steps``) steps from ``x0 = temperature·noise``;
        at temperature 0 no noise is drawn and the result is deterministic. ``known``/``known_mask
        [B,U,7]`` are externally given components (e.g. true durations): they are returned
        exactly. Regression: the prediction with known components substituted.
        ``noise [B,U,7]`` is precomputed standard noise instead of the generator (the ONNX graph
        takes it as input, like temperature, which may then be a tensor). A ``[B]`` temperature
        tensor sets one per phrase: rows with zero get zero noise.
        ``guide = (g0, weight)`` extrapolates the velocity field from the condition ``g0`` through
        ``g``; ``weight`` broadcasts to ``[B,U,7]``, 1 is the plain sample (CFM only).
        """
        if (known is None) != (known_mask is None):
            raise ValueError("known and known_mask must be given together")
        valid = unit_valid(n_units, g.shape[1])
        fixed = self._fixed(valid, known_mask)
        value = torch.zeros(*g.shape[:2], Y_DIM, device=g.device)
        if known is not None and known_mask is not None:
            value = torch.where(known_mask > 0, known.float(), value)
        if not self.generative:
            return apply_mask(torch.where(fixed, value, self.head(g).float()), valid)
        if noise is not None:
            noise = scaled(temperature, noise.to(value))
        elif isinstance(temperature, Tensor) or temperature > 0:
            noise = scaled(temperature, _noise(value, generator))
        else:
            noise = torch.zeros_like(value)
        start = torch.zeros(g.shape[0], device=g.device)
        return self._integrate(g, noise, noise, start, steps, valid, value, fixed, guide)

    def refine(
        self,
        g: Tensor,
        y_true: Tensor,
        n_units: Tensor,
        *,
        t0: float | Tensor,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        known_mask: Tensor | None = None,
    ) -> Tensor:
        """Pseudo-predicted prosody for teacher forcing: the truth, noised to time ``t0``, is
        integrated on to 1. ``t0`` is a number or ``[B]``; rows with ``t0 = 1`` return ``y_true``
        exactly, ``t0 = 0`` gives a full sample. ``known_mask`` components stay true.
        Regression: the prediction with true ``known_mask`` components, and rows with
        ``t0 >= 1`` are the truth (the caller need not know the head type).
        """
        y = y_true.float()
        valid = unit_valid(n_units, y.shape[1])
        fixed = self._fixed(valid, known_mask)
        t = torch.as_tensor(t0, dtype=torch.float32, device=y.device).expand(y.shape[0])
        t = t.clamp(0.0, 1.0)
        tt = t[:, None, None]
        if not self.generative:
            pred = torch.where(fixed, y, self.head(g).float())
            return apply_mask(torch.where(tt >= 1.0, y, pred), valid)
        noise = _noise(y, generator)
        return self._integrate(g, (1.0 - tt) * noise + tt * y, noise, t, steps, valid, y, fixed)

    # ----------------------------------------------------------------------------------------
    # token-rate heads
    # ----------------------------------------------------------------------------------------

    def _token_state(self, h: Tensor, g: Tensor, batch: dict[str, Tensor]) -> Tensor:
        """Trunk ``[B,T,TOKEN_DIM]``: phoneme + its unit's condition (pauses have none)."""
        tok_unit = batch["tok_unit"]
        own = g.gather(1, tok_unit.clamp(min=0).unsqueeze(-1).expand(-1, -1, g.shape[-1]))
        own = own.masked_fill((tok_unit < 0).unsqueeze(-1), 0.0)
        return F.gelu(self.tok_h(h) + self.tok_g(own))

    def share_logits(self, h: Tensor, g: Tensor, batch: dict[str, Tensor]) -> Tensor:
        """Logit of a token's duration share within its unit ``[B,T]``; 0 outside voiced tokens.

        ``vocula.units.token_durations`` takes the softmax within the unit. Phoneme units always
        have share 1, so zeros are returned without computation.
        """
        if self.share_out is None:
            return h.new_zeros(h.shape[:2])
        logits = self.share_out(self._token_state(h, g, batch)).squeeze(-1)
        return logits.masked_fill(batch["tok_unit"] < 0, 0.0)

    @staticmethod
    def share_loss(share_logits: Tensor, share: Tensor, batch: dict[str, Tensor]) -> Tensor:
        """KL(true shares ‖ softmax of logits within the unit), mean over units of 2+ tokens.

        KL rather than CE: the minimum is exactly 0 at the true shares, so the logged number
        reads without a target-entropy correction. Their gradients are the same.
        """
        tok_unit = batch["tok_unit"]
        speech = tok_unit >= 0
        # logits outside voiced tokens are not read (they may hold -inf from log(share))
        logits = share_logits.float().masked_fill(~speech, 0.0)
        index = torch.arange(batch["unit_nucleus"].shape[1], device=logits.device)
        member = tok_unit.unsqueeze(-1) == index
        low = torch.finfo(logits.dtype).min
        norm = torch.where(member, logits.unsqueeze(-1), low).logsumexp(dim=1)
        log_q = logits - norm.gather(1, tok_unit.clamp(min=0))
        p = share.float()
        kl = torch.where(speech, torch.xlogy(p, p) - p * log_q, torch.zeros_like(p))
        several = (member.sum(dim=1) >= 2).sum().clamp(min=1)
        return kl.sum() / several

    def micro(self, h: Tensor, g: Tensor, batch: dict[str, Tensor]) -> Tensor:
        """Token-rate excitation control ``[B,T,3]``: F0 residual in semitones
        (``tanh·cfg.f0_residual_st``), creak logit, jitter amplitude logit; with ``noise_am`` a
        fourth channel is the HF noise AM depth logit (``[B,T,4]``). 0 on padding.

        The residual captures what a three-points-per-syllable spline misses (fast pitch moves,
        consonant microprosody). It is bounded so the planner, not this head, drives intonation.
        """
        out = self.micro_out(self._token_state(h, g, batch)).float()
        residual = torch.tanh(out[..., :1]) * self.f0_residual_st
        mask = length_mask(batch["n_tokens"], h.shape[1])
        return apply_mask(torch.cat([residual, out[..., 1:]], dim=-1), mask)
