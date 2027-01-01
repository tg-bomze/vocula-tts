"""Synthesis for the service: batches of sentences from different requests, streaming."""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from ..export.runtime import frontend_key, known_languages
from ..frontend import resolve_stress_mode
from ..frontend.samples import samples
from ..infer import (
    PAUSE_SECONDS,
    Synthesizer,
    batch_groups,
    join_waves,
    limit_threads,
    sentence_seed,
)
from ..lang.ru import NothingToPronounce
from ..markup import FocusTracker
from ..textpool import FrontendPool, text_sentences
from ..types import Utterance
from .config import Settings
from .voice import load_model

log = logging.getLogger("vocula.serve")
FloatArray = NDArray[np.float32]
T = TypeVar("T")
STREAM_AHEAD = 3  # sentences of one stream in the text processes at once


@dataclass
class Options:
    """Synthesis settings of one request."""

    speaker: int = 0
    speed: float = 1.0
    temperature: float = 0.0
    seed: int = 0
    controls: Mapping[str, float] | None = None
    stressed: bool = False
    stress_mode: str = "lite"
    focus: bool = True
    language: str = "auto"

    def group(self) -> tuple[Any, ...]:
        """Batch key: sentences with the same key are synthesized together."""
        controls = tuple(sorted((self.controls or {}).items()))
        return self.speaker, float(self.speed), float(self.temperature), controls


@dataclass
class _Job:
    utts: list[Utterance]
    prosody: list[FloatArray | None]
    options: Options
    future: Future[list[FloatArray]] = field(default_factory=Future)


@dataclass
class Counters:
    requests: int = 0
    streams: int = 0
    batches: int = 0
    sentences: int = 0
    audio_seconds: float = 0.0
    busy_seconds: float = 0.0


class FairLock:
    """A lock taken in the order of arrival. ``threading.Lock`` may give it back to the thread
    that has just released it, and a long text would then keep the model from the streams."""

    def __init__(self) -> None:
        self._guard = threading.Lock()  # held for a moment, never while waiting
        self._waiting: deque[threading.Event] = deque()
        self._taken = False

    def __enter__(self) -> None:
        with self._guard:
            if not self._taken:
                self._taken = True
                return
            turn = threading.Event()
            self._waiting.append(turn)
        turn.wait()

    def __exit__(self, *_: object) -> None:
        with self._guard:
            if self._waiting:  # handed over: the lock stays taken
                self._waiting.popleft().set()
            else:
                self._taken = False


class ParsedCache:
    """The last ``size`` sentences parsed by the text processes. The utterances are shared by
    requests, not copied: nobody in the service changes them."""

    def __init__(self, size: int) -> None:
        self.size = size
        self._items: OrderedDict[Hashable, list[Utterance]] = OrderedDict()
        self._lock = threading.Lock()

    def find(self, key: Hashable) -> list[Utterance] | None:
        with self._lock:
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
            return found

    def keep(self, key: Hashable, utts: list[Utterance]) -> None:
        with self._lock:
            self._items[key] = utts
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)


class Batcher(threading.Thread):
    """Synthesis thread: takes the waiting requests and synthesizes their sentences in batches."""

    def __init__(self, tts: TTS) -> None:
        super().__init__(name="vocula-batcher", daemon=True)
        self.tts = tts
        self.jobs: queue.Queue[_Job | None] = queue.Queue()

    def submit(self, job: _Job) -> Future[list[FloatArray]]:
        self.jobs.put(job)
        return job.future

    def stop(self) -> None:
        self.jobs.put(None)

    def _collect(self, first: _Job) -> list[_Job]:
        jobs, wait = [first], self.tts.settings.batch_window_ms / 1000
        deadline = time.monotonic() + wait
        while sum(len(job.utts) for job in jobs) < self.tts.batch_size:
            try:
                left = deadline - time.monotonic()
                job = self.jobs.get(timeout=left) if left > 0 else self.jobs.get_nowait()
            except queue.Empty:
                break
            if job is None:
                self.jobs.put(None)
                break
            jobs.append(job)
        return jobs

    def run(self) -> None:
        while (first := self.jobs.get()) is not None:
            jobs = self._collect(first)
            groups: dict[tuple[Any, ...], list[_Job]] = {}
            for job in jobs:
                groups.setdefault(job.options.group(), []).append(job)
            for members in groups.values():
                try:
                    waves = self.tts.synthesize_jobs(members)
                except BaseException as error:  # noqa: BLE001 — the error goes to the requests
                    for job in members:
                        job.future.set_exception(error)
                    continue
                for job, result in zip(members, waves, strict=True):
                    job.future.set_result(result)


def _graph_engine(model: Any, settings: Settings) -> Any:
    """CUDA graph engine with the service's shapes.

    Under load batches come in any shape; each graph costs ~8 MB, and the graph pool holds the
    peak of the largest frame-stage run (batch 32 × 1536 frames — ~1.8 GB). Hence in the service:
    coarse text steps (``GRAPH_BUCKETS=coarse``), batches ``GRAPH_BATCHES``, geometric frame
    buckets (``FRAME_GROWTH``) and a limit on rows × frames of one frame-stage run
    (``MAX_BATCH_FRAMES``). Under load without HTTP (random batches of 1–32 sentences) the
    defaults give 1.7 GB of GPU memory and xRT ~2020 versus 3.3 GB and ~1860 without the limit.
    """
    from ..engine import Buckets, GraphEngine

    if settings.graph_buckets == "fine":
        steps: dict[str, int] = {}
    elif settings.graph_buckets == "coarse":
        steps = {"tokens": 32, "words": 16, "chars": 64, "units": 16, "frames": 128}
    else:
        raise ValueError(f"GRAPH_BUCKETS={settings.graph_buckets!r}: coarse or fine")
    buckets = Buckets(
        batch=settings.graph_batches,
        frame_growth=settings.frame_growth,
        max_batch_frames=settings.max_batch_frames or None,
        **steps,  # type: ignore[arg-type]
    )
    return GraphEngine(model, buckets=buckets, max_graphs=settings.max_graphs)


class TTS:
    """Model, synthesizer, batcher and service counters."""

    def __init__(self, settings: Settings, worker: int = 0, workers: int = 1) -> None:
        self.settings = settings
        self.worker, self.workers = worker, workers
        self.device = settings.resolve_device()
        self.compile = settings.resolve_compile(self.device)
        if self.device == "cpu":
            limit_threads(settings.torch_threads)
        started = time.perf_counter()
        # model on CPU: the frontend pool starts in Synthesizer before the model moves to GPU
        model, self.meta, self.adapter = load_model(settings.model_path, settings.adapter_path)
        workers = settings.resolve_frontend_workers(self.device)
        self.synth = Synthesizer(
            model,
            self.device,
            engine=settings.resolve_engine(self.device),
            compile=self.compile,
            frontend_workers=workers,
            homographs=settings.homographs,
            userdict=settings.lexicon,
            enhance=settings.enhance,
            pitch_smoothing=settings.pitch_smoothing,
            text_passes=settings.text_passes,
            frontend_cache=settings.frontend_cache,
        )
        if self.synth.engine is not None:
            self.synth.engine = _graph_engine(self.synth.model, settings)
        self.sample_rate = self.synth.sample_rate
        engine = self.synth.engine
        self.batch_size = settings.batch_size or (
            engine.max_batch if engine is not None else (16 if self.device == "cuda" else 4)
        )
        self.voices: list[str] = list(self.synth.cfg.model.speakers)
        self.default_voice = self._default_voice(settings.default_voice)
        self.lock = FairLock()  # model: batches and stream chunks take turns
        # On CPU the model always runs in one thread: every thread that calls torch gets its own
        # team of OpenMP workers, and the teams of the request threads fight for the cores.
        self.model_thread = (
            ThreadPoolExecutor(1, thread_name_prefix="vocula-model")
            if self.device == "cpu"
            else None
        )
        # sentences of streams parsed by the text processes; without them ``synth`` has a cache
        self.parsed = ParsedCache(settings.frontend_cache)
        self.counters = Counters()
        self.batcher = Batcher(self)
        self.batcher.start()
        self.load_seconds = time.perf_counter() - started
        log.info(
            "model %s%s on %s (engine %s, compile %s, frontend processes %d, batch %d): "
            "%d voices, default %s; loaded in %.1f s",
            settings.model_name or settings.model_path,
            f" + adapter {settings.adapter_path}" if self.adapter else "",
            self.device, settings.resolve_engine(self.device), self.compile, workers,
            self.batch_size, len(self.voices), self.voices[self.default_voice],
            self.load_seconds,
        )  # fmt: skip
        if settings.api_key is None:
            log.warning("API_KEY is not set: everyone who can reach the port can use the service")

    def _default_voice(self, name: str | None) -> int:
        if not name:
            return 0
        if name not in self.voices:
            raise ValueError(f"DEFAULT_VOICE={name!r}: no such voice; have {self.voices[:10]}")
        return self.voices.index(name)

    # ----------------------------------------------------------------------------------------

    def voice_index(self, voice: str | int | None) -> int:
        """Request voice → speaker index. An unknown name (e.g. ``alloy`` from OpenAI clients)
        gives the default voice unless ``STRICT_VOICE``."""
        if voice is None or voice == "":
            return self.default_voice
        if isinstance(voice, int) or (isinstance(voice, str) and voice.isdigit()):
            index = int(voice)
            if 0 <= index < len(self.voices):
                return index
        elif voice in self.voices:
            return self.voices.index(voice)
        if self.settings.strict_voice:
            raise ValueError(f"no voice {voice!r}; see GET /v1/audio/voices")
        return self.default_voice

    def warm(self) -> float:
        """Warmup: graphs and FFT plans for common shapes before the first request.

        With ``COMPILE`` also every Dynamo stage variant met at run time: batch 1 and larger
        (torch always specializes size 1), a sentence of one windowed attention block and
        longer, stream chunks at the start, middle and end of a sentence. Otherwise the first
        such shape recompiles a stage mid-service and synthesis stalls for 40–160 s.
        """
        started = time.perf_counter()
        engine = self.synth.engine
        model = self.synth.cfg.model
        built_in = samples(model.language, model.languages)
        language = model.language
        # a greeting and a question in every language, then a phrase of several stream chunks
        first = " ".join(text for text in built_in.usual if text.endswith(("!", "?")))
        texts = (first, built_in.long)

        def passes() -> None:
            if engine is not None:
                engine.warm(batch_sizes=tuple(b for b in engine.buckets.batch))
            if self.compile != "off":
                # shorter than one windowed attention block (32 tokens) and longer
                short = self.synth.sentences(built_in.short, language=language)
                long = self.synth.sentences(built_in.long, language=language)
                for batch in (short, long, short * 2, long * 2, short + long):
                    if engine is not None:  # both graphs of the token stage
                        engine.warm(batch, batch_sizes=(len(batch),))
                    self.synth.synthesize(batch, batch_size=self.batch_size)
            self.synth.speak(texts[0], language=language, batch_size=self.batch_size)
            for text in texts:
                for _ in self.synth.stream(
                    text,
                    self.settings.stream_chunk_frames,
                    language=language,
                    chunk_growth=self.settings.stream_chunk_growth,
                    max_chunk_frames=self.settings.stream_max_chunk_frames,
                ):
                    pass

        self._run(passes)
        return time.perf_counter() - started

    def close(self) -> None:
        self.batcher.stop()
        if self.model_thread is not None:
            self.model_thread.shutdown(wait=False)
        self.synth.close()

    # ----------------------------------------------------------------------------------------

    def _tracker(self, text: str, options: Options) -> FocusTracker:
        model = self.synth.cfg.model
        return FocusTracker(
            text,
            normalize=not options.stressed,
            language=model.text_language(options.language),
            languages=model.languages,
        )

    def _sentences(self, text: str, options: Options) -> tuple[list[Utterance], list[Any]]:
        tracker = self._tracker(text, options)
        source = tracker.text if options.focus else text
        utts = self._frontend(source, options)
        if options.focus:
            rows = [self.synth.focus_rows(tracker, utt) for utt in utts]
        else:
            rows = [None] * len(utts)
        return utts, rows

    def _frontend(self, text: str, options: Options) -> list[Utterance]:
        pool = self.synth.pool
        if pool is None:
            return self.synth.sentences(
                text,
                stressed=options.stressed,
                stress_mode=options.stress_mode,
                language=options.language,
            )
        futures = self._submit(pool, text_sentences(text), options)
        languages = self.synth.cfg.model.languages
        utts = [known_languages(utt, languages) for utt in pool.utterances(futures)]
        if not utts:
            raise NothingToPronounce("nothing to pronounce in the text")
        return utts

    def _submit(
        self, pool: FrontendPool, sentences: Sequence[str], options: Options
    ) -> list[Future[list[list[Utterance]]]]:
        cfg = self.synth.cfg
        return pool.submit(
            sentences,
            normalize=not options.stressed,
            stressed=options.stressed,
            stress_mode=resolve_stress_mode(options.stress_mode, cfg.model.smp),
            max_cand=cfg.model.max_cand,
            limit=cfg.data.max_tokens,
            language=cfg.model.text_language(options.language),
            languages=cfg.model.languages,
        )

    def _spoken(self, text: str, options: Options) -> Iterator[tuple[Utterance, FloatArray | None]]:
        """Sentences of a stream with their focus rows, parsed as the stream needs them. Never
        takes the model's turn: other requests use the model meanwhile."""
        tracker = self._tracker(text, options)
        source = tracker.text if options.focus else text
        pool = self.synth.pool
        if pool is None:
            utts = self.synth.iter_sentences(
                source,
                stressed=options.stressed,
                stress_mode=options.stress_mode,
                language=options.language,
            )
        else:
            utts = self._pooled(pool, text_sentences(source), options)
        for utt in utts:
            yield utt, self.synth.focus_rows(tracker, utt) if options.focus else None

    def _pooled(
        self, pool: FrontendPool, sentences: Sequence[str], options: Options
    ) -> Iterator[Utterance]:
        """Sentences parsed by the text processes in order, ``STREAM_AHEAD`` at a time: a long
        text must not fill their queue. Repeated sentences come from ``self.parsed``."""
        model = self.synth.cfg.model

        def start(sentence: str) -> Callable[[], list[Utterance]]:
            key = frontend_key(
                sentence, stressed=options.stressed,
                stress_mode=resolve_stress_mode(options.stress_mode, model.smp),
                max_cand=model.max_cand, normalize=not options.stressed,
                userdict=self.synth.userdict, language=model.text_language(options.language),
            )  # fmt: skip
            known = None if key is None else self.parsed.find(key)
            if known is not None:
                return lambda: known
            futures = self._submit(pool, [sentence], options)

            def wait() -> list[Utterance]:
                utts = [known_languages(utt, model.languages) for utt in pool.utterances(futures)]
                if key is not None:
                    self.parsed.keep(key, utts)
                return utts

            return wait

        left, count = iter(sentences), 0
        started: deque[Callable[[], list[Utterance]]] = deque()
        while True:
            started.extend(start(item) for item in islice(left, STREAM_AHEAD - len(started)))
            if not started:
                break
            for utt in started.popleft()():
                count += 1
                yield utt
        if not count:
            raise NothingToPronounce("nothing to pronounce in the text")

    def _run(self, call: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """A model call in its turn: in the model thread on CPU, under the lock on GPU."""
        if self.model_thread is not None:
            return self.model_thread.submit(call, *args, **kwargs).result()
        with self.lock:
            return call(*args, **kwargs)

    def _timed(self, call: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """A call that counts as busy time of the model; run it with ``_run``."""
        started = time.perf_counter()
        try:
            return call(*args, **kwargs)
        finally:
            self.counters.busy_seconds += time.perf_counter() - started

    def synthesize_jobs(self, jobs: list[_Job]) -> list[list[FloatArray]]:
        """Sentences of one group's requests in shared batches (batcher thread). When there are
        many, each batch takes its own turn, so that streams go on in between."""
        options = jobs[0].options
        utts = [utt for job in jobs for utt in job.utts]
        rows = [row for job in jobs for row in job.prosody]
        seeds = [sentence_seed(job.options.seed, utt.text) for job in jobs for utt in job.utts]
        groups = [list(range(len(utts)))]
        if len(utts) > self.batch_size:  # the same batches as ``synthesize`` makes of them all
            engine = self.synth.engine
            size = self.batch_size if engine is None else min(self.batch_size, engine.max_batch)
            groups = batch_groups([len(utt) for utt in utts], size)
        waves: dict[int, FloatArray] = {}
        for group in groups:
            spoken = self._run(
                self._timed,
                self.synth.synthesize,
                [utts[i] for i in group],
                seeds=[seeds[i] for i in group],
                prosody=[rows[i] for i in group],
                speaker=options.speaker,
                speed=options.speed,
                temperature=options.temperature,
                controls=options.controls,
                batch_size=self.batch_size,
            )
            waves.update(zip(group, (item.wave for item in spoken), strict=True))
        self.counters.batches += 1
        self.counters.sentences += len(utts)
        out, start = [], 0
        for job in jobs:
            out.append([waves[i] for i in range(start, start + len(job.utts))])
            start += len(job.utts)
        return out

    def speak(self, text: str, options: Options) -> FloatArray:
        """Text → whole waveform (blocks the request thread until done)."""
        utts, rows = self._sentences(text, options)
        waves = self.batcher.submit(_Job(utts, rows, options)).result()
        wave = join_waves(waves, round(PAUSE_SECONDS * self.sample_rate))
        self.counters.requests += 1
        self.counters.audio_seconds += len(wave) / self.sample_rate
        return wave

    def stream(self, text: str, options: Options) -> Iterator[FloatArray]:
        """Text → waveform in chunks, the same as ``Synthesizer.stream``. Only the model runs in
        its turn, chunk by chunk; the text is parsed outside of it."""
        self.counters.streams += 1
        gap = np.zeros(round(PAUSE_SECONDS * self.sample_rate), dtype=np.float32)
        for index, (utt, rows) in enumerate(self._spoken(text, options)):
            if index:
                self.counters.audio_seconds += len(gap) / self.sample_rate
                yield gap
            chunks = self.synth.stream_utterance(
                utt,
                self.settings.stream_chunk_frames,
                prosody=rows,
                seed=sentence_seed(options.seed, utt.text),
                temperature=options.temperature,
                speed=options.speed,
                controls=options.controls,
                speaker=options.speaker,
                chunk_growth=self.settings.stream_chunk_growth,
                max_chunk_frames=self.settings.stream_max_chunk_frames,
            )
            while (chunk := self._run(self._timed, next, chunks, None)) is not None:
                self.counters.audio_seconds += len(chunk) / self.sample_rate
                yield chunk

    def health(self) -> dict[str, Any]:
        engine, pool = self.synth.engine, self.synth.pool
        works = self.batcher.is_alive() and not (pool is not None and pool.broken())
        info: dict[str, Any] = {
            "status": "ok" if works else "failed",
            "device": self.device,
            "engine": self.settings.resolve_engine(self.device),
            "compile": self.compile,
            "model": self.settings.model_name or str(self.settings.model_path),
            "step": self.meta.get("step"),
            "adapter": None if self.adapter is None else self.adapter.as_dict(),
            "language": self.synth.cfg.model.language,
            "languages": list(self.synth.cfg.model.languages),
            "voices": len(self.voices),
            "default_voice": self.voices[self.default_voice],
            "sample_rate": self.sample_rate,
            "batch_size": self.batch_size,
            "frontend_workers": 0 if pool is None else pool.workers,
            "counters": vars(self.counters),
            "pid": os.getpid(),
            "worker": self.worker,
            "workers": self.workers,
        }
        if engine is not None:
            info["graphs"] = {"captures": engine.stats.captures, "replays": engine.stats.replays}
        if self.device == "cuda":
            info["cuda_allocated_mb"] = round(torch.cuda.memory_allocated() / 2**20, 1)
            info["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / 2**20, 1)
        return info
