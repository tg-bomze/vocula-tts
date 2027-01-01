"""``vocula-export``: checkpoint → ONNX graphs and the ``vocula.json`` descriptor."""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import TEXT_PASSES, TEXT_PASSES_HELP
from ..hub import resolve_source
from ..model.renderer import SHARPEN_BINS, FilterParams, Renderer
from ..model.text import build_text_batch
from ..model.vocula import Plan, Vocula
from ..types import CONTROL_NAMES, Y_DIM, Utterance
from ..units import (
    pause_floor,
    round_durations,
    smooth_f0,
    speaker_f0_hz,
    token_durations,
)
from . import runtime
from .runtime import FORMAT, META_FILE, PLAN_FILE, QUESTION_FILE, RENDER_FILE, OnnxPlan

# Operators allowed in the graphs (ai.onnx domain, opset 17). All of them are available in
# onnxruntime for CPU, WASM and mobile. New operators are added here deliberately.
ALLOWED_OPS: frozenset[str] = frozenset({
    "Abs", "Add", "And", "ArgMax", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape",
    "Conv", "ConvTranspose", "Cos", "CumSum", "Div", "Equal", "Erf", "Exp", "Expand", "Flatten",
    "Floor", "Gather", "GatherElements", "Gemm", "Greater", "GreaterOrEqual", "Identity", "IsNaN",
    "LayerNormalization", "Less", "LessOrEqual", "Log", "MatMul", "Max", "Min", "Mod", "Mul",
    "Neg", "Not", "Or", "Pad", "Pow", "Range", "Reciprocal", "ReduceMax", "ReduceMean",
    "ReduceMin", "ReduceSum", "Relu", "Reshape", "Round", "ScatterElements", "Shape", "Sigmoid",
    "Sign", "Sin", "Slice", "Softmax", "Softplus", "Split", "Sqrt", "Squeeze", "Sub", "Tanh",
    "Tile", "Transpose", "Unsqueeze", "Where",
})  # fmt: skip
# Quantized (QDQ) graphs add only this pair.
QUANT_OPS: frozenset[str] = frozenset({"QuantizeLinear", "DequantizeLinear"})
# Node name scopes of the DSP part of the render graph: quantization leaves them alone.
DSP_SCOPES: tuple[str, ...] = ("/gains/", "/harm/", "/noise/")
# Windows up to this size use one DFT matrix (no permutations); longer ones are decomposed
# (``_Branch``).
DIRECT_DFT_MAX = 256

# Text inputs of the plan graph (``int64``, batch axis 1); the exporter drops the ones unused
# by the configuration, and the effective list is written to ``vocula.json``.
_TEXT_INPUTS: tuple[str, ...] = (
    "ids", "stress", "word", "word_pos", "punct_prev", "punct_next", "pause_class", "var_ids",
    "var_stress", "n_cand", "label", "given", "cand_char", "cand_yo", "chars", "char_word",
    "sent_type", "focus", "speaker", "tok_unit", "unit_nucleus", "unit_word", "gap_unit",
    "gap_side", "carrier",
)  # fmt: skip
_PLAN_OUTPUTS: tuple[str, ...] = (
    "h", "c", "dur", "prosody", "f0_hz", "unit_y", "probs", "control_values",
)  # fmt: skip
_RENDER_INPUTS: tuple[str, ...] = (
    "h", "c", "dur", "tok_unit", "prosody", "pulse", "noise", "span",
)  # fmt: skip
# Variable-length axes (axis 0, a batch of one phrase, is fixed).
_PLAN_AXES: dict[str, str] = {
    **dict.fromkeys(("ids", "stress", "word", "word_pos", "punct_prev", "punct_next"), "T"),
    **dict.fromkeys(("pause_class", "var_ids", "var_stress", "tok_unit", "gap_unit"), "T"),
    **dict.fromkeys(("gap_side", "carrier", "h", "dur"), "T"),
    **dict.fromkeys(("n_cand", "label", "given", "cand_char", "cand_yo", "probs"), "W"),
    **dict.fromkeys(("chars", "char_word"), "C"),
    **dict.fromkeys(("unit_nucleus", "unit_word", "noise", "unit_y", "unit_prosody"), "U"),
    **dict.fromkeys(("prosody", "f0_hz"), "F"),
}
_RENDER_AXES: dict[str, str] = {
    **dict.fromkeys(("h", "dur", "tok_unit"), "T"),
    "prosody": "L",
    "pulse": "S_pulse",
    "noise": "S_noise",
    "wave": "N",
}


def _size(x: Tensor, axis: int) -> Tensor:
    """Axis length as a ``long [1]`` tensor: kept in the graph when tracing, not baked in."""
    return torch._shape_as_tensor(x)[axis : axis + 1]


# ============================================================================================
# Plan graph
# ============================================================================================


class _PlanGraph(nn.Module):
    """``Vocula._plan`` for one phrase without excitation, with tensor lengths.

    Differs from the original only in form: the frame count stays a tensor (``int()`` would
    bake in the example's length), lengths come from shapes, planner noise is an input.
    Stress of unmarked words is argmax, as in ``Vocula.synthesize`` by default;
    ``dur_scale`` and ``enhance`` go into the graph as constants. A neutral ``unit_prosody``
    (rows ``(1, 0, 0)``) adds exactly zero, giving the same plan as without it. ``rise`` is the
    final rise of yes/no questions (``Vocula.raise_questions``).
    """

    def __init__(
        self, model: Vocula, keys: Sequence[str], *, enhance: bool = False, rise: bool = False
    ) -> None:
        super().__init__()
        self.rise = rise
        self.model = model
        self.keys = tuple(keys)
        self.enhance = enhance

    def forward(self, *inputs: Tensor) -> tuple[Tensor, ...]:
        model = self.model
        batch = dict(zip(self.keys, inputs, strict=False))
        noise, temperature, speed, controls, shift, prosody = inputs[len(self.keys) :]
        batch["n_tokens"] = _size(batch["tok_unit"], 1)
        batch["n_words"] = _size(batch["n_cand"], 1)
        batch["n_chars"] = _size(batch["chars"], 1)
        batch["n_units"] = _size(batch["unit_nucleus"], 1)
        speaker = batch["speaker"]
        if not model.cfg.model.marks_questions:  # off: the graph has no such input
            batch["focus"] = torch.full_like(batch["focus"], -1)

        h, stress_exp, probs, _, mask = model.guided_text(batch, hard=True)
        values = model._control_values(model.controls.predict(h, mask), controls, shift)
        c = model.controls.embed(values, speaker)
        g = model.planner.condition(h, stress_exp, batch, c)
        y = model.planner.sample(g, batch["n_units"], temperature=temperature, noise=noise)
        if model.asks:
            y = model.raise_questions(
                y, g, c, stress_exp, batch, noise, temperature, hard=True, rise=self.rise
            )
        y = model.apply_prosody(y, prosody, batch["n_units"])
        share = model.planner.share_logits(h, g, batch)
        dur_f = token_durations(
            y.float(), share.float(), batch, model.stats, model.cfg.model.plan_unit
        )
        dur_f = dur_f * (model.dur_scale.float() / speed)
        dur = round_durations(dur_f, batch)
        if self.enhance:
            dur = pause_floor(dur, dur_f, batch)
        total = dur.sum(dim=1).max().clamp(min=1)
        micro = model.planner.micro(h, g, batch)
        weights = model.upsampler.weights(h, dur, batch["n_tokens"], total)  # type: ignore[arg-type]
        contours = model._contours(batch, y, dur, micro, weights, total)  # type: ignore[arg-type]
        if self.enhance:
            contours = model.enhance_contours(contours, speaker)
        f0_st = smooth_f0(
            contours.spline + contours.residual, dur.sum(dim=1), model.cfg.model.pitch_smoothing
        )  # the window is baked into the graph on export
        f0_hz = speaker_f0_hz(f0_st, speaker, model.stats)
        return h, c, dur, model._prosody(contours), f0_hz, y, probs, values


# ============================================================================================
# Render graph
# ============================================================================================


class _Gains(nn.Module):
    """Filter parameters → branch gains. A separate module for the ``/gains/`` name scope."""

    def __init__(self, renderer: Renderer) -> None:
        super().__init__()
        self._renderer = (renderer,)  # a tuple: do not register the module twice

    def forward(self, env: Tensor, ap: Tensor, phase: Tensor) -> tuple[Tensor, Tensor]:
        return self._renderer[0]._gains(FilterParams(env, ap, phase))


class _Sharpen(nn.Module):
    """``Renderer.sharpened`` with allowed operators (``logsumexp`` through ``ReduceMax``)."""

    def __init__(self, renderer: Renderer) -> None:
        super().__init__()
        self._renderer = (renderer,)

    def forward(self, env: Tensor) -> Tensor:
        renderer = self._renderer[0]
        raw = env.float()
        flat = raw.reshape(-1, 1, raw.shape[-1])
        pad = SHARPEN_BINS // 2
        kernel = renderer.get_buffer("sharpen_kernel").to(raw.dtype)
        smooth = F.conv1d(F.pad(flat, (pad, pad), mode="replicate"), kernel).reshape(raw.shape)
        sharp = smooth + renderer.sharpen * (raw - smooth)
        sharp = sharp + (self._power(raw) - self._power(sharp))
        return sharp.to(env.dtype)

    @staticmethod
    def _power(x: Tensor) -> Tensor:
        """Log of the frame power: ``log Σ exp(x)`` over bins."""
        peak = x.amax(-1, keepdim=True)
        return peak + torch.log(torch.exp(x - peak).sum(-1, keepdim=True))


class _Heads(nn.Module):
    """Filter heads. A separate module for the ``/heads/`` name scope: quantization uses it to
    find the layer whose weight alone is converted to int8.

    ``mask=None`` means all frames are real (batch-1 graph): the same numbers as
    ``Renderer.heads`` with an all-``True`` mask, but without mask ``Where``/``Mul`` nodes.
    """

    def __init__(self, renderer: Renderer) -> None:
        super().__init__()
        self._renderer = (renderer,)
        self.sharpen = _Sharpen(renderer) if renderer.sharpen != 1.0 else None

    def forward(self, h: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor, Tensor]:
        renderer = self._renderer[0]
        if mask is not None:
            params = renderer.heads(h, mask)
            return params.env, params.ap, params.phase.float()
        parts = renderer.head(h).split(renderer.bins, dim=-1)
        env = parts[0] if self.sharpen is None else self.sharpen(parts[0])
        ap = parts[1]
        phase = math.pi * torch.tanh(parts[2]) if renderer.phase_head else torch.zeros_like(env)
        return env, ap, phase.float()


def _factor(size: int) -> tuple[int, int]:
    """``size = N1·N2`` with the smallest ``N1 + N2`` (``N1 ≥ N2``): 600 → 25×24, 120 → 12×10."""
    small = max(d for d in range(1, math.isqrt(size) + 1) if size % d == 0)
    return size // small, small


class _Branch(nn.Module):
    """Filter branch for export: STFT → gain (and phase rotation) → iSTFT on ``MatMul``.

    Equals ``Renderer._shape`` for one phrase. Gains arrive for frames ``[start−m, end+m)``
    (``m`` is the renderer margin), excitation with ``reach`` extra subframes plus half a window
    on each side, so subframe positions relative to gain frames are the same for every chunk:
    the first subframe lies ``shift`` samples from the centre of the first frame.

    The DFT of a window ``W = N1·N2`` is a mixed-radix Cooley–Tukey decomposition: sample
    ``n = n1 + N1·n2``, frequency ``k = N2·k1 + k2``. Forward: a length-``N2`` DFT over ``n2`` —
    one ``[2·N2, N2]`` matrix for all subframes; then over ``n1``, a separate ``[2·N1, 2·K1]``
    matrix per ``k2`` with the twiddle factor ``exp(−2πi·n1·k2/W)`` folded in (batched
    ``MatMul``; only the ``K1`` frequencies up to ``bins`` are kept). Inverse: the same steps in
    reverse order, with the inverse-DFT frequency weights folded into the matrices.
    Multiplications per subframe: ``≈ 2W·(N1 + N2)`` instead of ``W·(W + 2)`` for a direct
    DFT — six times fewer for a 600 window. A window no longer than ``DIRECT_DFT_MAX`` (noise,
    120) is cheaper as one ``[W, 2·bins]`` matrix (``direct``): axis permutations there cost
    more than the saved multiplications. Before the inverse DFT the spectrum stays in the
    decomposition layout ``[N2, J, 2·K1]``, and frame parameters are permuted into it at frame
    rate. ``matrices`` builds the matrices from the window-length ``tables``. Slicing into
    subframes and overlap-add use ``Slice``/``Concat``/``Pad`` in blocks of ``sub_hop`` samples
    (the window is zero-padded to a multiple of the hop). Profile on rukk-full (1 thread):
    phrase render 23.5 → 15.2 ms.
    """

    norm: Tensor

    def __init__(
        self,
        window: Tensor,
        norm: Tensor,
        sub_hop: int,
        hop: int,
        margin: int,
        *,
        direct: bool | None = None,
    ) -> None:
        super().__init__()
        size = int(window.numel())
        reach = (size // 2 - 1) // sub_hop
        self.size, self.bins, self.sub_hop, self.hop = size, size // 2 + 1, sub_hop, hop
        self.skip = reach * sub_hop + size // 2
        self.shift = margin * hop - hop // 2 - reach * sub_hop
        # gain frames of both neighbours of every subframe must lie inside [start−m, end+m)
        if size % 2 or self.shift < 0 or (reach * sub_hop - hop // 2) // hop > margin - 2:
            raise ValueError(
                f"window {size} with step {sub_hop} does not fit into a {margin}-frame margin"
            )
        self.blocks = -(-size // sub_hop)  # blocks of sub_hop samples per subframe
        self.tail = self.blocks * sub_hop - size  # zero padding of the window to a multiple of hop
        self.direct = size <= DIRECT_DFT_MAX if direct is None else bool(direct)
        n1, n2 = (size, 1) if self.direct else _factor(size)
        self.n1, self.n2, self.k1 = n1, n2, -(-self.bins // n2)
        # frequency k = N2·k1 + k2: inverse DFT weight (DC and Nyquist counted once, zeros past
        # bins) in the [N2 (k2), K1 (k1), 1] layout
        k = n2 * np.arange(self.k1)[None, :, None] + np.arange(n2)[:, None, None]
        weight = np.where(k < self.bins, 2.0 / size, 0.0)
        weight[(k == 0) | (k == self.bins - 1)] = 1.0 / size
        angle = 2.0 * math.pi * np.arange(size, dtype=np.float64) / size
        self.tables: dict[str, np.ndarray[Any, Any]] = {
            "cos": np.cos(angle).astype(np.float32),
            "sin": np.sin(angle).astype(np.float32),
            "window": window.detach().cpu().numpy().astype(np.float32),
            "weight": weight.astype(np.float32),
            "ramp": np.arange(size, dtype=np.int64),
        }
        self.register_buffer("norm", norm.detach().float().clone(), persistent=False)

    def matrices(self, t: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """DFT matrices from ``tables``: the element ``exp(±2πi·m/W)`` is taken from the cosine
        and sine tables at ``m mod W``. In the graph these are nodes over constants: the runtime
        evaluates them once at load time, and the file stores only window-length tables.

        Direct DFT as one matrix: ``forward1 [W, 2·bins]`` (with the window) and ``inverse1
        [2·bins, W]`` (with frequency weights and the window). Decomposition ``n = n1 + N1·n2``,
        ``k = N2·k1 + k2``: ``forward2 [2·N2, N2]`` is the DFT over ``n2``; ``forward1 [N2, 2·N1,
        2·K1]`` is over ``n1`` with the twiddle (phase ``n1·k/W``), one matrix per ``k2``;
        ``inverse1 [N2, 2·K1, 2·N1]`` and ``inverse2 [N2, 2·N2]`` are the inverses.
        """
        size, n1, n2, k1 = self.size, self.n1, self.n2, self.k1
        ramp, cos, sin, window, weight = (t[k] for k in ("ramp", "cos", "sin", "window", "weight"))
        if self.direct:
            index = (ramp[:, None] * ramp[None, : self.bins]) % size  # [W (n), bins (k)]
            c, s = cos[index], sin[index]
            scale = weight.reshape(-1, 1)  # [bins, 1]
            return {
                "forward1": torch.cat([c, -s], dim=1) * window[:, None],
                "inverse1": torch.cat([scale * c.t(), -scale * s.t()], dim=0) * window,
            }
        index = (ramp[:n2, None] * ramp[None, :n2] * n1) % size  # 2π·k2·n2/N2
        c2, s2 = cos[index], sin[index]
        k = n2 * ramp[None, :k1, None] + ramp[:n2, None, None]  # [N2 (k2), K1 (k1), 1]
        index = (ramp[None, None, :n1] * k) % size  # [N2, K1, N1 (n1)]: phase n1·k/W
        c, s = cos[index], sin[index]
        ct, st = c.transpose(1, 2), s.transpose(1, 2)  # [N2, N1, K1]
        return {
            "window": window,
            "forward2": torch.cat([c2, -s2], dim=0),  # [re k2; im k2] ← n2
            # [re n1; im n1] → [re k1; im k1], e^{−iφ}
            "forward1": torch.cat([torch.cat([ct, -st], dim=2), torch.cat([st, ct], dim=2)], dim=1),
            # [re k1; im k1] → [re n1; im n1], e^{+iφ}, with frequency weights
            "inverse1": torch.cat(
                [
                    torch.cat([weight * c, weight * s], dim=2),
                    torch.cat([-weight * s, weight * c], dim=2),
                ],
                dim=1,
            ),
            "inverse2": torch.cat([c2, -s2], dim=1),  # n2 ← [re k2; im k2], real part
        }

    def _frames(self, source: Tensor) -> Tensor:
        """``[1, (J−1)·sub_hop + W]`` → subframes ``[J, W]``."""
        blocks = F.pad(source, (0, self.tail)).reshape(-1, self.sub_hop)
        last = self.blocks - 1
        parts = [blocks[r : r - last if r < last else None] for r in range(self.blocks)]
        frames = torch.stack(parts, dim=1).reshape(-1, self.blocks * self.sub_hop)
        return frames[:, : self.size]

    def _overlap_add(self, frames: Tensor) -> Tensor:
        """Subframes ``[J, W]`` → overlap-added sum ``[1, (J−1)·sub_hop + W]``."""
        frames = F.pad(frames, (0, self.tail)).reshape(-1, self.blocks, self.sub_hop)
        last = self.blocks - 1
        wave = None
        for r in range(self.blocks):
            part = F.pad(frames[:, r], (0, 0, r, last - r))
            wave = part if wave is None else wave + part
        assert wave is not None
        out = wave.reshape(1, -1)
        return out[:, : -self.tail] if self.tail else out

    def analyze(self, source: Tensor, m: Mapping[str, Tensor]) -> Tensor:
        """Excitation → subframe spectrum ``[N2 (k2), J, 2·K1]`` (``re k1``, then ``im k1``;
        frequency ``k = N2·k1 + k2``; frequencies past ``bins`` are spare, the inverse DFT
        cancels them)."""
        if self.direct:
            return torch.matmul(self._frames(source), m["forward1"])[None]  # [1, J, 2·bins]
        n1, n2 = self.n1, self.n2
        x = (self._frames(source) * m["window"]).reshape(-1, n2, n1)  # [J, N2 (n2), N1]
        y = torch.matmul(m["forward2"], x)  # [J, 2·N2 (re k2, im k2), N1]
        y = y.reshape(-1, 2, n2, n1).permute(2, 0, 1, 3).reshape(n2, -1, 2 * n1)
        return torch.matmul(y, m["forward1"])

    def synthesize(self, spec: Tensor, m: Mapping[str, Tensor]) -> Tensor:
        """Spectrum ``[N2, J, 2·K1]`` → overlap-added windows ``[1, (J−1)·sub_hop + W]``."""
        if self.direct:
            return self._overlap_add(torch.matmul(spec[0], m["inverse1"]))
        n1, n2 = self.n1, self.n2
        z = torch.matmul(spec, m["inverse1"])  # [N2 (k2), J, 2·N1 (re n1, im n1)]
        z = z.reshape(n2, -1, 2, n1).permute(2, 0, 1, 3).reshape(2 * n2, -1)
        y = torch.matmul(m["inverse2"], z)  # [N2 (n2), J·N1]
        y = y.reshape(n2, -1, n1).permute(1, 0, 2).reshape(-1, self.size)
        return self._overlap_add(y * m["window"])

    def _spread(self, value: Tensor) -> Tensor:
        """Frame parameter ``[1, P, bins]`` → spectrum layout ``[N2 (k2), P, K1]``."""
        value = F.pad(value[0], (0, self.k1 * self.n2 - self.bins))
        return value.reshape(-1, self.k1, self.n2).permute(2, 0, 1)

    def forward(
        self, source: Tensor, gain: Tensor, phase: Tensor | None, tables: Mapping[str, Tensor]
    ) -> Tensor:
        """``source [1, S]``, ``gain``/``phase [1, n + 2m, bins]`` → ``[1, n·hop]``;
        ``tables`` is ``self.tables`` as tensors (graph inputs when tracing)."""
        m = self.matrices(tables)
        spec = self.analyze(source, m)
        re, im = spec[..., : self.k1], spec[..., self.k1 :]  # [N2, J, K1]
        # subframe positions in integers, as in Renderer._shape
        rel = torch.arange(torch._shape_as_tensor(spec)[1]) * self.sub_hop + self.shift
        frame = torch.div(rel, self.hop, rounding_mode="trunc")
        weight = ((rel - frame * self.hop).float() / self.hop)[:, None]

        def at_subframes(value: Tensor) -> Tensor:
            # parameters are permuted at frame rate (2–8 times fewer frames than subframes);
            # a + w·(b − a), not lerp: exporting lerp adds a Where over the whole spectrum
            value = self._spread(value)
            left = value.index_select(1, frame)
            return left + weight * (value.index_select(1, frame + 1) - left)

        g = at_subframes(gain)
        if phase is None:
            re, im = re * g, im * g
        else:
            angle = at_subframes(phase)
            cos, sin = angle.cos() * g, angle.sin() * g
            re, im = re * cos - im * sin, re * sin + im * cos
        wave = self.synthesize(torch.cat([re, im], dim=2), m)
        wave = wave[:, self.skip : -self.skip]
        return (wave.reshape(1, -1, self.sub_hop) * self.norm).reshape(1, -1)


class _RenderGraph(nn.Module):
    """``Vocula._render`` for one phrase; inputs as built by ``runtime.render_feeds``.

    ``span = (lo, start, end, F)``: ``prosody`` covers frames ``[lo, lo + L)`` (the decoder
    input); decoder output is taken for frames ``[start−m, end+m)``, repeating the edge frame
    of the phrase (same as index clamping in ``Renderer._shape``).

    Frame masks do not enter the graph: for one phrase
    the window ``[lo, hi)`` lies within ``[0, F)``, where ``F = sum(dur)``, so the upsampler mask
    is identically ``True`` there and the decoder and heads run without it, saving a couple of
    ``Where`` nodes per decoder block per chunk.
    """

    def __init__(self, model: Vocula) -> None:
        super().__init__()
        self.model = model
        audio, renderer = model.cfg.audio, model.renderer
        self.margin = renderer.margin_frames
        self.heads = _Heads(renderer)
        self.gains = _Gains(renderer)
        self.harm = _Branch(
            renderer.harm_window, renderer.harm_norm, audio.harm_hop, audio.hop, self.margin
        )
        self.noise = _Branch(
            renderer.noise_window, renderer.noise_norm, audio.noise_hop, audio.hop, self.margin
        )

    def forward(
        self,
        h: Tensor,
        c: Tensor,
        dur: Tensor,
        tok_unit: Tensor,
        prosody: Tensor,
        pulse: Tensor,
        noise: Tensor,
        span: Tensor,
        *tables: Tensor,
    ) -> Tensor:
        model = self.model
        lo, start, end, total = span[0], span[1], span[2], span[3]
        hi = lo + torch._shape_as_tensor(prosody)[1]
        n_tokens = _size(dur, 1)
        window: dict[str, Any] = {"start": lo, "end": hi}
        weights = model.upsampler.weights(h, dur, n_tokens, total, **window)  # type: ignore[arg-type]
        frames, feats, _ = model.upsampler(
            h, dur, n_tokens, total, pause=tok_unit < 0, weights=weights, **window
        )
        h_f = model.decoder(frames, feats, prosody, None, c)
        index = torch.arange(start - self.margin, end + self.margin).clamp(min=0)
        index = torch.minimum(index, total - 1) - lo
        env, ap, phase = self.heads(h_f.index_select(1, index), None)
        gain_harm, gain_noise = self.gains(env, ap, phase)
        given = dict(zip(self.tables(), tables, strict=True))
        split = {
            name: {key[len(name) + 1 :]: value for key, value in given.items()
                   if key.startswith(name + "_")}
            for name in ("harm", "noise")
        }  # fmt: skip
        wave = self.harm(pulse, gain_harm, phase, split["harm"])
        return wave + self.noise(noise, gain_noise, None, split["noise"])

    def tables(self) -> dict[str, np.ndarray[Any, Any]]:
        """DFT tables of both branches under the trace input names (``harm_cos`` …)."""
        return {
            f"{name}_{key}": value
            for name, branch in (("harm", self.harm), ("noise", self.noise))
            for key, value in branch.tables.items()
        }


def _inline_tables(path: Path, tables: Mapping[str, np.ndarray[Any, Any]]) -> None:
    """Turn the render graph's table inputs into initializers: the runtime folds the DFT matrix
    nodes over them into constants at load time, whereas the exporter would bake the full
    matrices into the file."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    kept = [item for item in model.graph.input if item.name not in tables]
    del model.graph.input[:]
    model.graph.input.extend(kept)
    model.graph.initializer.extend(
        numpy_helper.from_array(value, name) for name, value in tables.items()
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


# ============================================================================================
# Export
# ============================================================================================


def _numpy_plan(plan: Plan, tok_unit: Tensor, seed: int = 0) -> OnnxPlan:
    """PyTorch plan (batch 1) → runtime plan: the same arrays in numpy."""

    def array(x: Tensor) -> Any:
        return x.detach().cpu().numpy()

    return OnnxPlan(
        h=array(plan.h.float()),
        c=array(plan.c.float()),
        dur=array(plan.dur),
        tok_unit=array(tok_unit),
        prosody=array(plan.prosody.float()),
        pulse=array(plan.pulse[0].float()),
        noise=array(plan.noise[0].float()),
        f0_hz=array(plan.f0_hz[0].float()),
        unit_y=array(plan.unit_y[0].float()),
        probs=array(plan.probs[0].float()),
        controls=array(plan.controls[0].float()),
        seed=seed,
    )


def _spec(model: Vocula) -> dict[str, Any]:
    """Sections of ``vocula.json`` that do not depend on the graph files."""
    cfg, renderer = model.cfg, model.renderer
    audio = cfg.audio
    return {
        "format": FORMAT,
        "name": cfg.name,
        "text": {
            "max_cand": cfg.model.max_cand,
            "smp": cfg.model.smp,
            "language": cfg.model.language,
            "plan_unit": cfg.model.plan_unit,
            "speakers": list(cfg.model.speakers),
            "controls": list(CONTROL_NAMES),
            "max_tokens": cfg.data.max_tokens,
        },
        "enhance": False,
        "planner": {
            "generative": bool(model.planner.generative),
            "steps": cfg.model.cfm_steps,
            "y_dim": Y_DIM,
            "dur_scale": float(model.dur_scale),
        },
        "render": {
            "sample_rate": audio.sample_rate,
            "hop": audio.hop,
            "margin": renderer.margin_frames,
            "field": model.decoder.receptive_field,
            "prosody": list(model.decoder.prosody_names),
            "pulse": {"win": audio.harm_win, "hop": audio.harm_hop},
            "noise": {"win": audio.noise_win, "hop": audio.noise_hop},
        },
        "excitation": {
            "sample_rate": audio.sample_rate,
            "hop": audio.hop,
            "f0_low": renderer.f0_low,
            "f0_high": renderer.f0_high,
            "jitter": bool(renderer.jitter),
            "creak": bool(renderer.creak),
            "creak_hz": renderer.creak_hz,
            "noise_am": bool(renderer.noise_am),
        },
    }


def _trace(
    graph: nn.Module,
    args: tuple[Tensor, ...],
    path: Path,
    inputs: Sequence[str],
    outputs: Sequence[str],
    axes: dict[str, str],
    opset: int,
) -> None:
    """Trace to ONNX with the legacy exporter: it keeps module scope names in node names
    (quantization uses them to tell DSP apart) and does not pull in the new one's dependencies."""
    with warnings.catch_warnings():
        # the tracer warns about every range check in Python; they hold for the example
        warnings.simplefilter("ignore")
        torch.onnx.export(
            graph,
            args,
            str(path),
            input_names=list(inputs),
            output_names=list(outputs),
            dynamic_axes={name: {1: axes[name]} for name in (*inputs, *outputs) if name in axes},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    _tidy(path)


def _tidy(path: Path) -> None:
    """Tidy the graph after the exporter; graph semantics do not change.

    * ``Identity`` over an initializer is how the exporter records weight reuse (second encoder
      pass, second Euler step). Quantization looks for weights among initializers: behind
      ``Identity`` it would miss them, and a shared weight would be stored twice, in int8 and
      in float. Consumers are rewired to the initializer itself.
    * Identical ``Constant`` nodes (close to a thousand in the plan graph, mostly scalars and
      axes) are merged into one: in a small model the graph structure weighs as much as the
      weights.
    """
    import onnx

    model = onnx.load(str(path))
    stored = {tensor.name for tensor in model.graph.initializer}
    outputs = {item.name for item in model.graph.output}
    alias: dict[str, str] = {}
    first: dict[bytes, str] = {}
    kept = []
    for node in model.graph.node:
        name = node.output[0]
        if node.op_type == "Identity" and node.input[0] in stored and name not in outputs:
            alias[name] = node.input[0]
            continue
        if node.op_type == "Constant" and name not in outputs:
            key = b"".join(attribute.SerializeToString() for attribute in node.attribute)
            if key in first:
                alias[name] = first[key]
                continue
            first[key] = name
        kept.append(node)
    for node in kept:
        for index, name in enumerate(node.input):
            node.input[index] = alias.get(name, name)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    onnx.save(model, str(path))


def graph_ops(path: str | Path) -> dict[str, int]:
    """Graph operators with node counts; a foreign-domain operator is ``domain::name``."""
    import onnx

    counts: dict[str, int] = {}
    for node in onnx.load(str(path), load_external_data=False).graph.node:
        name = node.op_type if node.domain in ("", "ai.onnx") else f"{node.domain}::{node.op_type}"
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def check_ops(path: str | Path, allowed: frozenset[str] = ALLOWED_OPS) -> dict[str, int]:
    """Check that the graph has only allowed operators; return their counts."""
    counts = graph_ops(path)
    extra = sorted(set(counts) - allowed)
    if extra:
        raise ValueError(f"{path}: operators outside the allowed list: {extra}")
    return counts


def graph_size(path: str | Path, top: int = 5) -> dict[str, Any]:
    """What the graph file is made of: bytes of weights, other constants and structure.

    ``weights`` are initializers with two or more axes (layer matrices, convolution kernels,
    embedding tables), ``constants`` are the remaining initializers and ``Constant`` node
    tensors, ``structure`` is everything else (nodes, names, shapes). ``largest`` lists the
    heaviest tensors.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    items: list[tuple[int, str, list[int], bool]] = []
    for tensor in model.graph.initializer:
        items.append((tensor.ByteSize(), tensor.name, list(tensor.dims), len(tensor.dims) >= 2))
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.HasField("t"):
                    tensor = attribute.t
                    items.append((tensor.ByteSize(), node.output[0], list(tensor.dims), False))
    items.sort(reverse=True)
    total = Path(path).stat().st_size
    weights = sum(size for size, _, _, heavy in items if heavy)
    constants = sum(size for size, _, _, heavy in items if not heavy)
    return {
        "bytes": total,
        "weights": weights,
        "constants": constants,
        "structure": total - weights - constants,
        "nodes": len(model.graph.node),
        "largest": [
            {"name": name, "shape": dims, "bytes": size} for size, name, dims, _ in items[:top]
        ],
    }


def graph_entry(path: str | Path, allowed: frozenset[str] = ALLOWED_OPS) -> dict[str, Any]:
    """Graph entry for ``vocula.json``: file, inputs and outputs, operators, file breakdown.

    Also checks that the graph is valid, its operators come from ``allowed``, and the DSP
    branches have no direct DFT as a convolution (``Conv``/``ConvTranspose``; the branches
    decompose the DFT, see ``_Branch``).
    """
    import onnx

    path = Path(path)
    model = onnx.load(str(path), load_external_data=False)
    onnx.checker.check_model(model)
    stored = {tensor.name for tensor in model.graph.initializer}
    for node in model.graph.node:
        dsp = any(scope in node.name for scope in DSP_SCOPES)
        if dsp and node.op_type in ("Conv", "ConvTranspose"):
            raise ValueError(
                f"{path}: node {node.name} in the DSP branch is a direct DFT by convolution"
            )
    return {
        "file": path.name,
        "inputs": [item.name for item in model.graph.input if item.name not in stored],
        "outputs": [item.name for item in model.graph.output],
        "ops": check_ops(path, allowed),
        "size": graph_size(path),
    }


def example_utterance(model: Vocula, text: str | None = None) -> Utterance:
    """Example phrase for tracing (``None`` — a built-in sentence in the model's language)."""
    from ..frontend import encode
    from ..frontend.samples import samples

    cfg = model.cfg.model
    if text is None:
        text = samples(cfg.language, cfg.languages).example
    return encode(
        text, stressed="+" in text, max_cand=cfg.max_cand, language=cfg.language,
        languages=cfg.languages,
    )  # fmt: skip


def export_model(
    model: Vocula,
    out_dir: str | Path,
    *,
    opset: int = 17,
    step: int = 0,
    frontend: str | None = None,
    frontend_full: str | None = None,
    enhance: bool = False,
) -> dict[str, Any]:
    """Export the model to ``out_dir``: ``plan.onnx``, ``render.onnx``, ``vocula.json`` and,
    for a model with ``question_rise``, ``plan-question.onnx``.

    Returns the contents of ``vocula.json``. ``frontend`` and ``frontend_full`` are the frontend
    fingerprints (token contract and code hash, ``vocula.frontend.fingerprint.stamp``) the model
    was trained with; the current ones by default. ``step`` is the checkpoint step, for
    reference. ``enhance`` bakes the soft F0 limit and minimum pauses into the plan graph (like
    ``Vocula.plan(enhance=True)``). The model is put in ``eval`` mode for the export; weights do
    not change.
    """
    from ..frontend.fingerprint import stamp

    if opset < 17:
        raise ValueError("opset >= 17 is required (LayerNormalization and integer Clip/Min/Mod)")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            meta = _spec(model)
            meta["enhance"] = bool(enhance)
            meta["pitch_smoothing"] = int(model.cfg.model.pitch_smoothing)
            current = stamp(model.cfg.model.languages)
            meta |= {
                "step": int(step),
                "frontend": frontend or current["frontend"],
                "frontend_full": frontend_full or current["frontend_full"],
                "languages": current["languages"],
                "opset": opset,
            }
            batch = build_text_batch([example_utterance(model)], [0], model.cfg.model.plan_unit)
            batch = {key: value.to(model.dur_scale.device) for key, value in batch.items()}
            n_units = batch["unit_nucleus"].shape[1]
            n_controls = len(CONTROL_NAMES)
            extra = {
                "noise": torch.zeros(1, n_units, Y_DIM),
                "temperature": torch.tensor(0.5),
                "speed": torch.tensor(1.0),
                "controls": torch.full((1, n_controls), float("nan")),
                "control_shift": torch.zeros(1, n_controls),
                "unit_prosody": torch.tensor([[[1.0, 0.0, 0.0]]]).expand(1, n_units, 3),
            }
            args = tuple(batch[key].long() for key in _TEXT_INPUTS) + tuple(extra.values())
            (target / QUESTION_FILE).unlink(missing_ok=True)  # from an earlier export
            plans = {"plan": PLAN_FILE}
            if model.asks and model.rises:
                plans["question"] = QUESTION_FILE
            for name, file in plans.items():
                _trace(
                    _PlanGraph(model, _TEXT_INPUTS, enhance=enhance, rise=name == "question"),
                    args,
                    target / file,
                    [*_TEXT_INPUTS, *extra],
                    _PLAN_OUTPUTS,
                    _PLAN_AXES,
                    opset,
                )

            # example chunk from the middle of the phrase: full margins on both sides
            plan = _numpy_plan(model.plan(batch, enhance=enhance), batch["tok_unit"])
            start = min(plan.frames - 1, meta["render"]["margin"] + meta["render"]["field"] + 1)
            feeds = runtime.render_feeds(meta["render"], plan, start, min(plan.frames, start + 8))
            render = _RenderGraph(model)
            tables = render.tables()
            args = tuple(
                torch.from_numpy(np.ascontiguousarray(feeds[key])) for key in _RENDER_INPUTS
            ) + tuple(torch.from_numpy(value) for value in tables.values())
            _trace(
                render, args, target / RENDER_FILE, [*_RENDER_INPUTS, *tables], ["wave"],
                _RENDER_AXES, opset,
            )  # fmt: skip
            _inline_tables(target / RENDER_FILE, tables)
    finally:
        model.train(was_training)
    files = {**plans, "render": RENDER_FILE}
    meta["graphs"] = {name: graph_entry(target / file) for name, file in files.items()}
    write_meta(target, meta)
    return meta


def write_meta(out_dir: str | Path, meta: dict[str, Any]) -> None:
    """Write ``vocula.json``."""
    text = json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    (Path(out_dir) / META_FILE).write_text(text, encoding="utf-8")


def verify(
    model: Vocula,
    out_dir: str | Path,
    texts: Sequence[str] | None = None,
    *,
    check_frontend: bool = True,
) -> dict[str, Any]:
    """Compare the exported float graphs with PyTorch on a few phrases (``None`` — the built-in
    sentences in the model's languages).

    Returns ``dur_equal`` (durations matched for all phrases), the number of ``checked`` phrases,
    how many of them were ``skipped`` because their durations differ, and the largest wave and F0
    deviations over the rest. ``check_frontend=False`` accepts an export stamped with another
    frontend. The wave agrees to ~1e-4 on quiet output: F0 from the two runtimes differs in
    the last digit, the pulse phase accumulates this difference, and pulses shift by millionths
    of a period. The filter alone (the same plan into both renderers) agrees to 1e-7. PyTorch
    synthesizes with the same ``enhance`` the graph was exported with.
    """
    from ..frontend.samples import samples

    if texts is None:
        texts = samples(model.cfg.model.language, model.cfg.model.languages).usual
    tts = runtime.OnnxTTS(out_dir, check_frontend=check_frontend)
    model.eval()
    report: dict[str, Any] = {
        "dur_equal": True, "checked": len(texts), "skipped": 0, "wave_max_abs": 0.0,
        "f0_max_rel": 0.0,
    }  # fmt: skip
    for index, text in enumerate(texts):
        utt = example_utterance(model, text)
        batch = build_text_batch(
            [utt], [0], model.cfg.model.plan_unit, focus=model.cfg.model.marks_questions
        )
        expected = model.synthesize(batch, seed=index, enhance=tts.enhance)
        plan = tts.plan(utt, seed=index)
        same = np.array_equal(plan.dur, expected["dur"].numpy())
        report["dur_equal"] = bool(report["dur_equal"] and same)
        if not same:
            report["skipped"] += 1
            continue
        wave = tts.render(plan, 0, plan.frames)
        f0 = expected["f0_hz"][0].numpy()
        report["wave_max_abs"] = max(
            report["wave_max_abs"], float(np.abs(wave - expected["wave"][0].numpy()).max())
        )
        report["f0_max_rel"] = max(report["f0_max_rel"], float(np.abs(plan.f0_hz / f0 - 1).max()))
    return report


def export(
    model_dir: str | Path,
    out_dir: str | Path,
    *,
    opset: int = 17,
    int8: bool = False,
    int8_graphs: Sequence[str] = ("render",),
    calibration_texts: Sequence[str] | None = None,
    check: bool = True,
    allow_frontend_mismatch: bool = False,
    enhance: bool = False,
    pitch_smoothing: int | None = None,
    text_passes: int | None = None,
) -> dict[str, Any]:
    """Checkpoint (a ``vocula.checkpoint`` directory) → export directory; returns ``vocula.json``.

    ``int8`` also quantizes (``vocula.export.quantize``; ``calibration_texts`` are calibration
    texts, preferably from validation; ``int8_graphs`` selects the graphs to quantize: by default
    only the render, the plan stays in float).
    ``check`` compares the float graphs with PyTorch and writes deviations to the ``verify``
    section. ``enhance``: see ``export_model``.
    ``pitch_smoothing`` overrides the saved F0 smoothing window (``None`` keeps the
    checkpoint's); it is baked into the plan graph, and so is ``text_passes``
    (``ModelConfig.text_passes``). ``allow_frontend_mismatch`` accepts a checkpoint of another
    frontend; the export keeps the checkpoint's fingerprint.
    """
    from ..checkpoint import load

    model, _, _, saved = load(
        model_dir, "cpu", allow_frontend_mismatch=allow_frontend_mismatch, deploy=True
    )
    if pitch_smoothing is not None:
        model.set_pitch_smoothing(pitch_smoothing)
    if text_passes is not None:
        model.set_text_passes(text_passes)
    meta = export_model(
        model, out_dir, opset=opset, step=int(saved.get("step", 0)), frontend=saved.get("frontend"),
        frontend_full=saved.get("frontend_full"), enhance=enhance,
    )  # fmt: skip
    if check:
        meta["verify"] = verify(model, out_dir, check_frontend=not allow_frontend_mismatch)
        write_meta(out_dir, meta)
    if int8:
        from .quantize import quantize

        quantize(
            out_dir, calibration_texts, graphs=int8_graphs,
            check_frontend=not allow_frontend_mismatch,
        )  # fmt: skip
        meta = runtime.read_meta(out_dir)
    return meta


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.3f} MB"


def summary(meta: dict[str, Any]) -> str:
    """Console report: size of each graph and what weighs most in it."""
    lines: list[str] = []
    sections = [("fp32", meta["graphs"])]
    if "int8" in meta:
        sections.append(("int8", meta["int8"]["graphs"]))
    for label, graphs in sections:
        for name, entry in graphs.items():
            size = entry["size"]
            heavy = size["largest"][0] if size["largest"] else {"name": "-", "bytes": 0}
            lines.append(
                f"{label} {name:8s} {entry['file']:18s} {_megabytes(size['bytes'])}: weights "
                f"{_megabytes(size['weights'])}, constants {_megabytes(size['constants'])}, "
                f"structure {_megabytes(size['structure'])}; nodes {size['nodes']}; largest "
                f"tensor {heavy['name']} ({_megabytes(heavy['bytes'])})"
            )
    lines.append(f"enhance (F0 limit, pauses): {'on' if meta.get('enhance') else 'off'}")
    if "verify" in meta:
        report = meta["verify"]
        durations = "match" if report["dur_equal"] else "DIFFER"
        skipped, checked = report.get("skipped", 0), report.get("checked")
        if skipped:
            durations += f" in {skipped} of the {checked} checked sentences"
        line = f"check against PyTorch: durations {durations}, "
        if skipped and skipped == checked:
            line += "wave and F0 not compared"
        else:
            line += "wave and F0 compared on the rest: " if skipped else ""
            line += f"wave ±{report['wave_max_abs']:.2e}, F0 ±{report['f0_max_rel']:.2e}"
        lines.append(line)
    if "int8" in meta:
        loss = meta["int8"]["fidelity"]
        lines.append("int8 vs float: " + ", ".join(f"{k} {v:.4g}" for k, v in loss.items()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vocula-export", description="Vocula: checkpoint → ONNX")
    parser.add_argument("--model", required=True,
                        help="checkpoint directory or Hub repository owner/name[/dir]")  # fmt: skip
    parser.add_argument("--out", required=True, help="export directory")
    parser.add_argument("--int8", action="store_true", help="also apply static int8 quantization")
    parser.add_argument("--int8-graphs", nargs="+", default=["render"],
                        choices=["plan", "render"], help="graphs to quantize (default: render, "
                        "the plan stays in float; plan render: both)")  # fmt: skip
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--texts", default=None, help="file with calibration texts, one per line")
    parser.add_argument(
        "--no-check", action="store_true", help="do not check the graphs against PyTorch"
    )
    parser.add_argument("--allow-frontend-mismatch", action="store_true")
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="bake a soft F0 limit and minimum pauses into the graph (off by default)",
    )
    parser.add_argument(
        "--pitch-smoothing",
        type=int,
        default=None,
        metavar="N",
        help="bake F0 smoothing over N frames (0: off; default: from the checkpoint)",
    )
    parser.add_argument("--text-passes", type=int, choices=TEXT_PASSES, help=TEXT_PASSES_HELP)
    args = parser.parse_args(argv)

    texts: list[str] | None = None
    if args.texts is not None:
        lines = Path(args.texts).read_text(encoding="utf-8").splitlines()
        texts = [line.strip() for line in lines if line.strip()]
    meta = export(
        resolve_source(args.model),
        args.out,
        opset=args.opset,
        int8=args.int8,
        int8_graphs=args.int8_graphs,
        calibration_texts=texts,
        check=not args.no_check,
        allow_frontend_mismatch=args.allow_frontend_mismatch,
        enhance=args.enhance,
        pitch_smoothing=args.pitch_smoothing,
        text_passes=args.text_passes,
    )
    print(summary(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
