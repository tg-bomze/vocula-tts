"""Synthesis engine on CUDA graphs: two stages with static shapes."""

from __future__ import annotations

import gc
import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import torch
from torch import Tensor

from .model.question import needs_rise
from .model.text import _CHAR_FILL, _TOKEN_FILL, _WORD_FILL, build_text_batch
from .model.vocula import Plan, TokenPlan, Vocula
from .types import CONTROL_NAMES, Utterance

# Text batch axes and padding of each key — as in build_text_batch and collate_layouts.
_AXIS: dict[str, str] = (
    dict.fromkeys(_TOKEN_FILL, "tokens")
    | dict.fromkeys(("tok_unit", "gap_unit", "gap_side", "carrier"), "tokens")
    | dict.fromkeys((*_WORD_FILL, "label"), "words")
    | dict.fromkeys(_CHAR_FILL, "chars")
    | dict.fromkeys(("unit_nucleus", "unit_word"), "units")
)
_FILL: dict[str, int] = (
    _TOKEN_FILL
    | _WORD_FILL
    | _CHAR_FILL
    | {"label": -1, "tok_unit": -1, "gap_unit": -1, "gap_side": 0, "carrier": 0}
    | {"unit_nucleus": -1, "unit_word": -1}
)
_ROW_KEYS: tuple[str, ...] = (
    "n_tokens", "n_words", "n_chars", "n_units", "sent_type", "focus", "speaker",
)  # fmt: skip
_TEXT_KEYS: tuple[str, ...] = (*_AXIS, *_ROW_KEYS)
_NEUTRAL = (1.0, 0.0, 0.0)  # neutral per-word prosody row
# Text batch keys read by the frame stage (``Vocula._plan_frames`` and rendering): their axes
# are tokens and units. A new key in ``_plan_frames`` is a ``KeyError`` in engine tests, not a
# silent bug.
_FRAME_TEXT_KEYS: tuple[str, ...] = ("n_tokens", "n_units", "speaker", "tok_unit", "unit_nucleus")
# The frame stage only passes ``probs`` (word axis) on to ``Plan``; rendering does not read it, so
# an empty placeholder is used instead and the frame graph does not depend on the word bucket.
_FRAME_TOKEN_FIELDS: tuple[str, ...] = tuple(f for f in TokenPlan._fields if f != "probs")


def bucket(size: int, step: int) -> int:
    """The smallest multiple of ``step`` not less than ``size`` (and not less than ``step``)."""
    if step < 1:
        raise ValueError("bucket step must be >= 1")
    return max(1, -(-int(size) // step)) * step


def _frame_shape(shape: tuple[int, ...]) -> tuple[int, int, int]:
    """Token-stage shape (batch, tokens, words, letters, units, …) → frame-stage axes."""
    return shape[0], shape[1], shape[4]


@dataclass(frozen=True)
class Buckets:
    """Shape buckets. Text axes are multiples of a step; the batch is the nearest size from
    ``batch``; frames are multiples of ``frames`` up to ``max_frames`` (beyond — the frame stage
    without a graph).

    ``frame_growth > 1`` — geometric frame buckets: each next step is at least the previous one
    × ``frame_growth`` (and a multiple of ``frames``), the last is ``max_frames``. Fewer steps
    (for 128 → 4096 and 1.25 — 16 instead of 32), padding up to ``frame_growth − 1`` of the length.

    ``max_batch_frames`` — limit on rows × frames in one frame-stage run: its peak memory
    (rendering at the sample rate) grows with this product (~37 KB per row frame: batch 32 ×
    1536 frames — ~1.8 GB, and the graph pool holds as much). The frame stage computes a larger
    batch in row chunks (``frame_rows``); rows are independent, so the sound is the same.
    """

    batch: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    tokens: int = 16
    words: int = 8
    chars: int = 32
    units: int = 8
    frames: int = 64
    max_frames: int = 4096
    frame_growth: float = 1.0
    max_batch_frames: int | None = None

    def __post_init__(self) -> None:
        if not self.batch or sorted(self.batch) != list(self.batch) or self.batch[0] < 1:
            raise ValueError("Buckets.batch: increasing sizes >= 1")
        if min(self.tokens, self.words, self.chars, self.units, self.frames) < 1:
            raise ValueError("bucket steps must be >= 1")
        if self.max_frames < self.frames:
            raise ValueError("Buckets.max_frames is smaller than the frame step")
        if not self.frame_growth >= 1.0:
            raise ValueError("Buckets.frame_growth must be >= 1")
        if self.max_batch_frames is not None and self.max_batch_frames < 1:
            raise ValueError("Buckets.max_batch_frames must be >= 1")

    def rows(self, n: int) -> int:
        """Batch bucket for ``n`` utterances."""
        for size in self.batch:
            if size >= n:
                return size
        raise ValueError(f"batch of {n} phrases exceeds the last bucket {self.batch[-1]}")

    def text(self, batch: Mapping[str, Tensor]) -> dict[str, int]:
        """Text axis buckets for the actual batch sizes."""
        return {
            "tokens": bucket(batch["ids"].shape[1], self.tokens),
            "words": bucket(batch["n_cand"].shape[1], self.words),
            "chars": bucket(batch["chars"].shape[1], self.chars),
            "units": bucket(batch["unit_nucleus"].shape[1], self.units),
        }

    def frame_rows(self, rows: int, total: int) -> int:
        """Rows per frame-stage run for ``total`` frames: all ``rows`` or the largest batch
        bucket within ``max_batch_frames`` (no smaller than the first bucket)."""
        budget = self.max_batch_frames
        if budget is None or rows * total <= budget:
            return rows
        fit = [size for size in self.batch if size <= rows and size * total <= budget]
        return fit[-1] if fit else self.batch[0]

    def frame(self, n_frames: int) -> int | None:
        """Frame bucket, or ``None`` if the utterance is longer than ``max_frames``."""
        size = bucket(max(1, n_frames), self.frames)
        if size > self.max_frames:
            return None
        if self.frame_growth > 1.0:
            rung = self.frames
            while rung < size:
                grown = bucket(math.ceil(rung * self.frame_growth), self.frames)
                rung = max(rung + self.frames, grown)
            size = min(rung, self.max_frames)
        return size


def pad_text_batch(
    batch: Mapping[str, Tensor], sizes: Mapping[str, int], rows: int
) -> dict[str, Tensor]:
    """Pad a text batch to ``sizes`` along the axes (``tokens``/``words``/``chars``/``units``)
    and to ``rows`` rows. Axes are padded with the same value as in ``build_text_batch``;
    padding rows copy the first row (their output is discarded)."""
    out: dict[str, Tensor] = {}
    n_rows = int(batch["speaker"].shape[0])
    if rows < n_rows:
        raise ValueError("batch bucket is smaller than the number of phrases")
    for key in _TEXT_KEYS:
        value = batch[key]
        axis = _AXIS.get(key)
        if axis is not None:
            extra = int(sizes[axis]) - int(value.shape[1])
            if extra < 0:
                raise ValueError(f"{key}: length {value.shape[1]} exceeds bucket {sizes[axis]}")
            if extra:
                tail = value.new_full((n_rows, extra, *value.shape[2:]), _FILL[key])
                value = torch.cat([value, tail], dim=1)
        if rows > n_rows:
            value = torch.cat([value, value[:1].expand(rows - n_rows, *value.shape[1:])], dim=0)
        out[key] = value
    return out


def fit_durations(dur: Tensor, n_tokens: Tensor, frames: int) -> Tensor:
    """Example durations for capturing the ``frames`` frame bucket.

    The first ``min(n_tokens, frames)`` tokens of a row get ``frames // used`` frames each, the
    rest 0: the sum never exceeds the buffer for any combination of buckets (including ``T``
    greater than ``F``). The example values do not affect the graph — the run just has to be valid.
    """
    n_tok = dur.shape[1]
    used = torch.clamp(torch.minimum(n_tokens, torch.full_like(n_tokens, frames)), min=1)
    per = frames // used
    keep = torch.arange(n_tok, device=dur.device)[None, :] < used[:, None]
    return (per[:, None] * keep).to(dur.dtype)


@dataclass
class EngineStats:
    """Engine counters: graph captures and replays, runs without a graph, padding."""

    captures: int = 0
    replays: int = 0
    eager: int = 0
    capture_failures: int = 0
    long_phrases: int = 0
    padded_rows: int = 0
    padded_tokens: int = 0
    padded_frames: int = 0
    keys: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Captured:
    """A captured graph: static inputs (filled via ``copy_``) and outputs."""

    graph: Any
    inputs: dict[str, Tensor]
    outputs: dict[str, Tensor]


class GraphEngine:
    """Batch synthesis in two stages with shape buckets; on CUDA — via CUDA graphs.

    ``graphs`` — capture graphs (by default, if the model is on CUDA); ``max_graphs`` —
    limit on the number of graphs, beyond which new shapes run without capture. The output of
    ``synthesize`` is as in ``Vocula.synthesize``, but the waveform length is the frame bucket
    (zeros past ``n_frames``).
    """

    def __init__(
        self,
        model: Vocula,
        *,
        buckets: Buckets | None = None,
        graphs: bool | None = None,
        max_graphs: int = 256,
        warmup: int = 2,
    ) -> None:
        self.model = model.eval()
        self.device = model.dur_scale.device
        self.buckets = buckets or Buckets()
        self.graphs = self.device.type == "cuda" if graphs is None else bool(graphs)
        if self.graphs and self.device.type != "cuda":
            raise ValueError("CUDA graphs need a model on CUDA (graphs=False: no capture)")
        self.max_graphs = int(max_graphs)
        self.warmup = max(1, int(warmup))
        self.stats = EngineStats()
        self._captured: dict[tuple[Any, ...], _Captured] = {}
        self._failed: set[tuple[Any, ...]] = set()  # shapes whose capture failed: no graph
        self._pools: dict[str, Any] = {}  # graph memory pools: token stage and frame stage
        self._shared: tuple[Tensor, Tensor] | None = None  # shared outputs of frame graphs
        self._side: Any = None  # warmup and capture stream

    @property
    def max_batch(self) -> int:
        return self.buckets.batch[-1]

    # ----------------------------------------------------------------------------------------
    # stages
    # ----------------------------------------------------------------------------------------

    @property
    def raises(self) -> bool:
        """The model raises the end of some questions, which takes a token graph of its own."""
        return self.model.asks and self.model.rises

    def _token_stage(
        self, inputs: dict[str, Tensor], *, enhance: bool, rise: bool
    ) -> dict[str, Tensor]:
        batch = {key: inputs[key] for key in _TEXT_KEYS}
        tokens = self.model._plan_tokens(
            batch,
            temperature=inputs["temperature"],
            speed=inputs["speed"],
            controls=inputs["controls"],
            control_shift=inputs["control_shift"],
            seed=inputs["seed"],
            hard=True,
            steps=None,
            generator=None,
            prosody=inputs["prosody"],
            enhance=enhance,
            rise=rise,
        )
        return dict(tokens._asdict())

    @staticmethod
    def _frame_inputs(
        inputs: Mapping[str, Tensor], tokens: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        """Frame-stage inputs: the text keys it needs and ``TokenPlan`` fields without ``probs``."""
        out = {key: inputs[key] for key in _FRAME_TEXT_KEYS}
        return out | {name: tokens[name] for name in _FRAME_TOKEN_FIELDS}

    @staticmethod
    def _frame_plan(inputs: dict[str, Tensor]) -> tuple[dict[str, Tensor], TokenPlan]:
        batch = {key: inputs[key] for key in _FRAME_TEXT_KEYS}
        probs = inputs["y"].new_zeros((inputs["y"].shape[0], 0, 0))  # rendering does not read it
        tokens = TokenPlan(**{name: inputs[name] for name in _FRAME_TOKEN_FIELDS}, probs=probs)
        return batch, tokens

    def _frame_stage(
        self, inputs: dict[str, Tensor], *, total: int, enhance: bool
    ) -> dict[str, Tensor]:
        batch, tokens = self._frame_plan(inputs)
        plan = self.model._plan_frames(batch, tokens, total, enhance=enhance)
        return {"wave": self.model._render(plan, 0, total), "f0_hz": plan.f0_hz}

    def _plan_stage(
        self, inputs: dict[str, Tensor], *, total: int, enhance: bool
    ) -> dict[str, Tensor]:
        """Second plan stage for the ``total`` frame bucket — ``Plan`` fields (for streaming;
        ``probs`` is an empty placeholder)."""
        batch, tokens = self._frame_plan(inputs)
        plan = self.model._plan_frames(batch, tokens, total, enhance=enhance)
        return {item.name: getattr(plan, item.name) for item in fields(Plan)}

    def _shared_outputs(self) -> tuple[Tensor, Tensor] | None:
        """Shared waveform and F0 buffer of frame graphs ``[max_batch, max_frames·hop]`` (graphs
        only). Created before the first capture, outside the graph pool."""
        if not self.graphs or self.device.type != "cuda":
            return None
        if self._shared is None:
            rows, frames = self.max_batch, self.buckets.max_frames
            self._shared = (
                torch.zeros(rows, frames * self.model.hop, device=self.device),
                torch.zeros(rows, frames, device=self.device),
            )
        return self._shared

    def _frames(
        self, inputs: dict[str, Tensor], shape: tuple[int, ...], total: int, enhance: bool
    ) -> dict[str, Tensor]:
        """Frame stage via the graph of shape (batch, tokens, units, frames). Waveform and F0 are
        slices of the shared buffer: the next run of any shape overwrites them, so copy them."""
        shared = self._shared_outputs()

        def run(x: dict[str, Tensor]) -> dict[str, Tensor]:
            out = self._frame_stage(x, total=total, enhance=enhance)
            if shared is None:
                return out
            result = {}
            for name, buffer in zip(("wave", "f0_hz"), shared, strict=True):
                value = out[name]
                rows, size = value.shape
                if value.dtype != buffer.dtype or rows > buffer.shape[0] or size > buffer.shape[1]:
                    return out  # does not fit — graph outputs, as without the shared buffer
                result[name] = buffer[:rows, :size]
                result[name].copy_(value)
            return result

        return self._run(("frames", *_frame_shape(shape), total, bool(enhance)), run, inputs)

    def _frames_split(
        self,
        inputs: dict[str, Tensor],
        shape: tuple[int, ...],
        n: int,
        step: int,
        total: int,
        enhance: bool,
    ) -> dict[str, Tensor]:
        """Frame stage in chunks of ``step`` rows (``Buckets.max_batch_frames``): each chunk is
        padded to a batch bucket, and its output is copied before the next chunk."""
        parts: dict[str, list[Tensor]] = {"wave": [], "f0_hz": []}
        for start in range(0, n, step):
            size = min(step, n - start)
            rows = self.buckets.rows(size)
            part = {key: self._pad_rows(value[start : start + size], rows)
                    for key, value in inputs.items()}  # fmt: skip
            out = self._frames(part, (rows, *shape[1:]), total, enhance)
            for name, pieces in parts.items():
                pieces.append(out[name][:size].clone())
        return {name: torch.cat(pieces) for name, pieces in parts.items()}

    # ----------------------------------------------------------------------------------------
    # capture and launch
    # ----------------------------------------------------------------------------------------

    def _capture(
        self,
        run: Callable[[dict[str, Tensor]], dict[str, Tensor]],
        inputs: dict[str, Tensor],
        pool: str = "frames",
    ) -> _Captured:
        static = {key: value.clone() for key, value in inputs.items()}
        current = torch.cuda.current_stream(self.device)
        if self._side is None:  # one stream for all captures: allocator caches per stream
            self._side = torch.cuda.Stream(device=self.device)
        side = self._side
        side.wait_stream(current)
        with torch.cuda.stream(side):
            for _ in range(self.warmup):  # cuFFT plan, lazy buffers, allocator — before capture
                run(static)
        current.wait_stream(side)
        if pool not in self._pools:
            self._pools[pool] = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        collecting = gc.isenabled()
        gc.disable()  # the collector could free CUDA objects mid-capture
        try:
            with torch.cuda.graph(graph, pool=self._pools[pool], capture_error_mode="thread_local"):
                outputs = run(static)
        finally:
            if collecting:
                gc.enable()
        # Warmup runs left blocks of their shape in the allocator cache (for batch 32 and
        # long utterances — hundreds of MB); the graph does not hold them — release to the driver.
        torch.cuda.empty_cache()
        return _Captured(graph, static, outputs)

    def _run(
        self,
        key: tuple[Any, ...],
        run: Callable[[dict[str, Tensor]], dict[str, Tensor]],
        inputs: dict[str, Tensor],
    ) -> dict[str, Tensor]:
        """Run a stage: by replaying a graph (captured on first sight of a shape) or directly.

        Graph outputs are its static buffers: the next run of the same shape overwrites them.
        """
        captured = self._captured.get(key)
        if captured is None:
            full = len(self._captured) >= self.max_graphs
            if not self.graphs or full or key in self._failed:
                self.stats.eager += 1
                return run(inputs)
            try:
                captured = self._capture(run, inputs, "tokens" if key[0] == "tokens" else "frames")
            except Exception as error:  # a capture failure does not break synthesis: no graph
                self._failed.add(key)
                self.stats.capture_failures += 1
                self.stats.eager += 1
                warnings.warn(
                    f"CUDA graph for shape {key!r} was not captured "
                    f"({type(error).__name__}: {error}); this shape runs without a graph",
                    stacklevel=3,
                )
                return run(inputs)
            self._captured[key] = captured
            self.stats.captures += 1
            self.stats.keys.append(repr(key))
        for name, value in inputs.items():
            captured.inputs[name].copy_(value)
        captured.graph.replay()
        self.stats.replays += 1
        return captured.outputs

    # ----------------------------------------------------------------------------------------
    # inputs
    # ----------------------------------------------------------------------------------------

    def _options(
        self,
        n: int,
        units: int,
        *,
        seed: int | Tensor,
        temperature: float | Tensor,
        speed: float | Tensor,
        controls: Tensor | None,
        control_shift: Tensor | None,
        prosody: Tensor | None,
    ) -> dict[str, Tensor]:
        """Synthesis options → per-utterance tensors ``[n, ...]`` on CPU."""
        n_controls = len(CONTROL_NAMES)

        def rows(value: float | Tensor, dtype: torch.dtype) -> Tensor:
            out = torch.as_tensor(value, dtype=dtype).detach().cpu().reshape(-1)
            return out.expand(n).clone() if out.numel() == 1 else out

        if isinstance(seed, Tensor):
            seeds = seed.detach().cpu().to(torch.long).reshape(-1).expand(n).clone()
        else:
            seeds = int(seed) + torch.arange(n, dtype=torch.long)  # as in Vocula._seeds
        rate = rows(speed, torch.float32)
        if not bool((rate > 0).all()):
            raise ValueError("speed must be positive")

        def vector(value: Tensor | None, fill: float) -> Tensor:
            if value is None:
                return torch.full((n, n_controls), fill)
            return torch.as_tensor(value, dtype=torch.float32).detach().cpu().expand(n, -1).clone()

        table = torch.tensor(_NEUTRAL).expand(n, units, 3).clone()
        if prosody is not None:
            given = torch.as_tensor(prosody, dtype=torch.float32).detach().cpu()
            given = given.expand(n, -1, -1) if given.ndim == 2 else given
            if given.shape[1] > units:
                raise ValueError("prosody covers more units than the batch has")
            table[:, : given.shape[1]] = given
        return {
            "seed": seeds,
            "temperature": rows(temperature, torch.float32),
            "speed": rate,
            "controls": vector(controls, float("nan")),  # NaN — keep the predicted value
            "control_shift": vector(control_shift, 0.0),
            "prosody": table,
        }

    @staticmethod
    def _pad_rows(value: Tensor, rows: int) -> Tensor:
        extra = rows - value.shape[0]
        return (
            value if extra <= 0 else torch.cat([value, value[:1].expand(extra, *value.shape[1:])])
        )

    # ----------------------------------------------------------------------------------------
    # synthesis
    # ----------------------------------------------------------------------------------------

    def _tokens(
        self,
        batch: Mapping[str, Tensor],
        *,
        seed: int | Tensor,
        temperature: float | Tensor,
        speed: float | Tensor,
        controls: Tensor | None,
        control_shift: Tensor | None,
        prosody: Tensor | None,
        enhance: bool,
        rise: bool | None = None,
    ) -> tuple[int, tuple[int, ...], dict[str, Tensor], dict[str, Tensor]]:
        """Token stage of a batch: padded row count, shape key, padded inputs on the device and
        the stage outputs (for a graph, its static buffers).

        Questions whose tone is raised at the end (``needs_rise``) take extra text and planner
        passes, so batches with and without them have separate graphs; ``rise`` forces one."""
        if rise is None:
            rise = self.raises and bool(needs_rise(dict(batch)).any())
        n = int(batch["speaker"].shape[0])
        rows = self.buckets.rows(n)
        sizes = self.buckets.text(batch)
        options = self._options(
            n, sizes["units"], seed=seed, temperature=temperature, speed=speed,
            controls=controls, control_shift=control_shift, prosody=prosody,
        )  # fmt: skip
        inputs = pad_text_batch(batch, sizes, rows)
        inputs |= {key: self._pad_rows(value, rows) for key, value in options.items()}
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        self.stats.padded_rows += rows - n
        self.stats.padded_tokens += rows * sizes["tokens"] - int(batch["n_tokens"].sum())
        shape = (rows, sizes["tokens"], sizes["words"], sizes["chars"], sizes["units"])
        shape += tuple(int(x) for x in batch["var_ids"].shape[2:])
        tokens = self._run(
            ("tokens", *shape, bool(enhance), rise),
            lambda x: self._token_stage(x, enhance=enhance, rise=rise),
            inputs,
        )
        return rows, shape, inputs, tokens

    @torch.inference_mode()
    def plan(
        self,
        batch: Mapping[str, Tensor],
        *,
        seed: int | Tensor = 0,
        temperature: float | Tensor = 0.0,
        speed: float | Tensor = 1.0,
        controls: Tensor | None = None,
        control_shift: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> Plan:
        """Plan for streaming (``Vocula.stream``): the token stage via a graph, the second plan
        stage without a graph with the exact frame count. The same plan as ``Vocula.plan`` with
        hard stress, up to rounding; batch padding rows are cut off.

        The token stage is the most launch-bound part of synthesis (accentor, SMP, CFM steps), so
        the graph shortens the time to the first chunk; render chunks run without a graph (their
        shapes depend on utterance length). Graph outputs are copied: the plan lives while chunks
        are produced.
        """
        n = int(batch["speaker"].shape[0])
        _, _, inputs, tokens = self._tokens(
            batch, seed=seed, temperature=temperature, speed=speed, controls=controls,
            control_shift=control_shift, prosody=prosody, enhance=enhance,
        )  # fmt: skip
        text = {key: inputs[key][:n] for key in _TEXT_KEYS}
        cut = TokenPlan(*(tokens[name][:n].clone() for name in TokenPlan._fields))
        total = max(1, int(cut.n_frames.max()))
        return self.model._plan_frames(text, cut, total, enhance=enhance)

    @torch.inference_mode()
    def stream(
        self,
        batch: Mapping[str, Tensor],
        chunk_frames: int,
        *,
        growth: float = 1.0,
        max_chunk: int | None = None,
        seed: int | Tensor = 0,
        temperature: float | Tensor = 0.0,
        speed: float | Tensor = 1.0,
        controls: Tensor | None = None,
        control_shift: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> Iterator[Tensor]:
        """One utterance → waveform in chunks ``[1, (end − start)·hop]``, like ``Vocula.stream``
        over ``Vocula.plan`` (boundaries — ``runtime.chunk_spans``), up to rounding.

        Everything up to the first chunk runs on graphs: the token stage, the second plan stage
        for the frame bucket (the plan is padded, as in ``synthesize``) and rendering of the first
        chunk — its frames ``[0, chunk_frames)`` are the same for all utterances of a bucket, so
        there is one graph. Later chunks are rendered without a graph from the plan cut to
        ``n_frames``: their position in the utterance varies, and they have time — while the
        previous one plays. An utterance longer than the last bucket runs without second-stage
        graphs.
        """
        from .export.runtime import chunk_spans

        if int(batch["speaker"].shape[0]) != 1:
            raise ValueError("engine streaming takes one phrase at a time")
        _, shape, inputs, tokens = self._tokens(
            batch, seed=seed, temperature=temperature, speed=speed, controls=controls,
            control_shift=control_shift, prosody=prosody, enhance=enhance,
        )  # fmt: skip
        count = max(1, int(tokens["n_frames"][0]))  # synchronization: frame count
        spans = list(chunk_spans(count, chunk_frames, growth, max_chunk))
        total = self.buckets.frame(count)
        frame_inputs = self._frame_inputs(inputs, tokens)
        if total is None:  # no graph, exact frames
            self.stats.long_phrases += 1
            text = {key: inputs[key] for key in _TEXT_KEYS}
            cut = TokenPlan(*(tokens[name].clone() for name in TokenPlan._fields))
            plan = self.model._plan_frames(text, cut, count, enhance=enhance)
            for start, end in spans:
                yield self.model._render(plan, start, end)
            return
        given = self._run(
            ("plan", *_frame_shape(shape), total, bool(enhance)),
            lambda x: self._plan_stage(x, total=total, enhance=enhance),
            frame_inputs,
        )
        first = min(int(chunk_frames), total)
        hop = self.model.hop
        plan = None
        if len(spans) > 1:
            # plan for the remaining chunks — a copy of the first row cut to the utterance frames.
            # Copied before the first-chunk graph and before yielding it: while it plays, another
            # utterance of the same shape will overwrite the plan graph outputs
            frames = {"prosody": count, "f0_hz": count, "pulse": count * hop, "noise": count * hop}
            plan = Plan(**{
                name: value[:1, : frames[name]].clone() if name in frames else value[:1].clone()
                for name, value in given.items()
            })  # fmt: skip
        wave = self._run(
            ("chunk", *_frame_shape(shape), total, first, bool(enhance)),
            lambda x: {"wave": self.model._render(Plan(**x), 0, first)},
            given,
        )["wave"]
        first_wave = wave[:1, : spans[0][1] * hop].clone()
        yield first_wave
        if plan is None:
            return
        for start, end in spans[1:]:
            yield self.model._render(plan, start, end)

    @torch.inference_mode()
    def synthesize(
        self,
        batch: Mapping[str, Tensor],
        *,
        seed: int | Tensor = 0,
        temperature: float | Tensor = 0.0,
        speed: float | Tensor = 1.0,
        controls: Tensor | None = None,
        control_shift: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> dict[str, Tensor]:
        """Text batch → the same as ``Vocula.synthesize`` (stress — argmax, CFM steps — from
        the config). Options are numbers or per-utterance tensors ``[B]`` (controls ``[B,n]`` or
        ``[n]``, prosody ``[B,U,3]``)."""
        n = int(batch["speaker"].shape[0])
        rows, shape, inputs, tokens = self._tokens(
            batch, seed=seed, temperature=temperature, speed=speed, controls=controls,
            control_shift=control_shift, prosody=prosody, enhance=enhance,
        )  # fmt: skip
        lengths = tokens["n_frames"][:n].tolist()  # the only synchronization
        longest = max(1, *lengths)
        total = self.buckets.frame(longest)
        frame_inputs = self._frame_inputs(inputs, tokens)
        if total is None:  # longer than the last bucket — no graph, exact frames
            self.stats.long_phrases += 1
            total = longest
            frames = self._frame_stage(frame_inputs, total=total, enhance=enhance)
        elif (step := self.buckets.frame_rows(rows, total)) < rows:
            frames = self._frames_split(frame_inputs, shape, n, step, total, bool(enhance))
        else:
            frames = self._frames(frame_inputs, shape, total, bool(enhance))
        self.stats.padded_frames += rows * total - sum(lengths)
        n_frames = tokens["n_frames"][:n].clone()
        return {
            "wave": frames["wave"][:n].clone(),
            "n_samples": n_frames * self.model.hop,
            "n_frames": n_frames,
            "dur": tokens["dur"][:n].clone(),
            "f0_hz": frames["f0_hz"][:n].clone(),
            "probs": tokens["probs"][:n].clone(),
            "unit_y": tokens["y"][:n].clone(),
            "controls": tokens["values"][:n].clone(),
        }

    @torch.inference_mode()
    def warm(
        self,
        utts: Sequence[Utterance] | None = None,
        *,
        batch_sizes: Sequence[int] = (1,),
        frames: Sequence[int] = (),
        enhance: bool = False,
    ) -> EngineStats:
        """Capture graphs in advance: token and frame stages for utterances ``utts`` (by default,
        the export example) at batch sizes ``batch_sizes``, plus the frame stage for the
        ``frames`` buckets — on example durations that fit the buffer (``fit_durations``)."""
        if utts is None:
            from .export.onnx import example_utterance

            utts = [example_utterance(self.model)]
        kind = self.model.cfg.model.plan_unit
        for size in batch_sizes:
            rows = [utts[i % len(utts)] for i in range(size)]
            batch = build_text_batch(rows, [0] * size, kind)
            self.synthesize(batch, enhance=enhance)
            if self.raises:  # the other graph of the token stage
                self._tokens(
                    batch, seed=0, temperature=0.0, speed=1.0, controls=None,
                    control_shift=None, prosody=None, enhance=enhance,
                    rise=not bool(needs_rise(batch).any()),
                )  # fmt: skip
            if not frames:
                continue
            _, shape, inputs, tokens = self._tokens(
                batch, seed=0, temperature=0.0, speed=1.0, controls=None,
                control_shift=None, prosody=None, enhance=enhance,
            )  # fmt: skip
            for count in frames:
                total = self.buckets.frame(count)
                if total is None:
                    continue
                dur = fit_durations(tokens["dur"], inputs["n_tokens"], total)
                frame_inputs = self._frame_inputs(inputs, tokens)
                frame_inputs |= {"dur": dur, "n_frames": dur.sum(dim=1)}
                self._frames(frame_inputs, shape, total, bool(enhance))
        return self.stats
