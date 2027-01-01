"""Speed: RTF on CPU and GPU, time to first audio, MAC/s."""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from ..hub import resolve_source
from ..infer import Synthesizer, strip_compiled
from ..model.count import count_parameters, estimate_macs
from ..types import Utterance

CPU_THREADS: tuple[int, ...] = (1, 2, 4)
GPU_BATCHES: tuple[int, ...] = (1, 64, 256)
CHUNK_FRAMES: tuple[int, ...] = (16, 32, 64)
XRT_BATCHES: tuple[int, ...] = (1, 4, 16)
STREAM_CHUNK = 16  # first chunk of the long stream
STREAM_GROWTH = 2.0  # chunk growth in the "growing" variant
BUSY_LOAD = 0.25  # 1-minute load average per core; above this the machine is busy
BUSY_GPU = 10.0  # GPU utilization from nvidia-smi, %; above this it is busy


def _copy(model: Any) -> Any:
    """Copy of the model for a synthesizer on another device, without ``compile_model``
    substitutions (compiled functions are bound to the original object)."""
    return strip_compiled(copy.deepcopy(model))


def _median_time(run: Callable[[], Any], repeats: int, warmup: int) -> float:
    for _ in range(warmup):
        run()
    times = []
    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        run()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def _cold(synth: Any) -> None:
    """Clear the frontend sentence cache, if any: a frontend measurement must measure it."""
    cache = getattr(synth, "cache", None)
    if cache is not None:
        cache.clear()


def _audio_seconds(synth: Synthesizer, utts: Sequence[Utterance], batch_size: int) -> float:
    spoken = synth.synthesize(utts, batch_size=batch_size)
    return sum(len(item.wave) for item in spoken) / synth.sample_rate


def cpu_rtf(
    synth: Synthesizer,
    utts: Sequence[Utterance],
    threads: Sequence[int] = CPU_THREADS,
    *,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, float]:
    """CPU RTF, one sentence at a time: ``{"thread count": RTF}``. The ``torch`` thread count
    is restored afterwards."""
    if synth.device.type != "cpu":
        raise ValueError("cpu_rtf needs a synthesizer on CPU")
    before = torch.get_num_threads()
    out: dict[str, float] = {}
    try:
        for count in threads:
            torch.set_num_threads(count)
            seconds = _audio_seconds(synth, utts, 1)
            elapsed = _median_time(lambda: synth.synthesize(utts, batch_size=1), repeats, warmup)
            out[str(count)] = elapsed / seconds
    finally:
        torch.set_num_threads(before)
    return out


def gpu_rtf(
    synth: Synthesizer,
    utts: Sequence[Utterance],
    batches: Sequence[int] = GPU_BATCHES,
    *,
    repeats: int = 3,
    warmup: int = 1,
    engine: str = "eager",
    compile: str = "off",
) -> dict[str, float] | str:
    """GPU RTF for batches of ``batches`` sentences (sentences cycle to fill the batch).
    Without CUDA, the string "n/a (reason)". The synthesizer's model is untouched: a copy goes
    to the GPU. ``engine="graph"`` is the CUDA-graph engine (``vocula.engine``; a batch larger
    than its last bucket runs in several passes)."""
    if not torch.cuda.is_available():
        return "n/a (no CUDA)"
    gpu = Synthesizer(_copy(synth.model), "cuda", engine=engine, compile=compile)
    out: dict[str, float] = {}
    for size in batches:
        batch = [utts[i % len(utts)] for i in range(size)]

        def run(batch: list[Utterance] = batch, size: int = size) -> None:
            gpu.synthesize(batch, batch_size=size)
            torch.cuda.synchronize()

        try:
            seconds = _audio_seconds(gpu, batch, size)
            out[str(size)] = _median_time(run, repeats, warmup) / seconds
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out[str(size)] = float("nan")
        except Exception as err:  # noqa: BLE001
            if engine == "eager":
                raise
            # an experimental engine must not break the other measurements (or the whole eval)
            return f"n/a (engine {engine} failed: {type(err).__name__}: {err})"
    return out


def first_audio_ms(
    synth: Synthesizer,
    texts: Sequence[str],
    chunks: Sequence[int] = CHUNK_FRAMES,
    *,
    threads: int = 1,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, float]:
    """Time to first audio in ms for chunks of ``chunks`` frames: median over texts and
    repeats. Counts everything between the text and the first chunk."""
    before = torch.get_num_threads()
    out: dict[str, float] = {}
    try:
        if synth.device.type == "cpu":
            torch.set_num_threads(threads)
        for chunk in chunks:
            times = [
                _median_time(
                    lambda text=text, chunk=chunk: next(synth.stream(text, chunk)), repeats, warmup
                )
                for text in texts
            ]
            out[str(chunk)] = 1000.0 * statistics.median(times)
    finally:
        torch.set_num_threads(before)
    return out


def xrt_texts(
    synth: Synthesizer,
    texts: Sequence[str],
    batches: Sequence[int] = XRT_BATCHES,
    *,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, float]:
    """xRT of the whole text (all ``texts`` as one) through ``speak``: frontend, sentence
    batches, joining. ``{"batch": audio seconds per second}``; the frontend cache is cold in
    every repeat."""
    text = " ".join(texts)
    seconds = len(synth.speak(text, batch_size=1, max_text_chars=None)) / synth.sample_rate
    out: dict[str, float] = {}
    for size in batches:

        def run(size: int = size) -> None:
            _cold(synth)
            synth.speak(text, batch_size=size, max_text_chars=None)
            if synth.device.type == "cuda":
                torch.cuda.synchronize()

        out[str(size)] = seconds / _median_time(run, repeats, warmup)
    return out


def stream_long(
    synth: Synthesizer,
    texts: Sequence[str],
    chunk: int = STREAM_CHUNK,
    *,
    growth: float = STREAM_GROWTH,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, dict[str, float]]:
    """A long text (``texts`` joined) streamed: time to the first chunk (ms) and RTF of the
    whole stream, with fixed chunks of ``chunk`` frames and with growing ones (``growth``)."""
    text = " ".join(texts)
    out: dict[str, dict[str, float]] = {}
    for name, rate in (("fixed", 1.0), ("growing", growth)):
        firsts: list[float] = []
        totals: list[float] = []
        samples = 0
        for index in range(max(0, warmup) + max(1, repeats)):
            _cold(synth)
            started = time.perf_counter()
            first = 0.0
            count = 0
            for piece in synth.stream(text, chunk, chunk_growth=rate):
                if not count:
                    first = time.perf_counter() - started
                count += len(piece)
            if index >= warmup:
                firsts.append(first)
                totals.append(time.perf_counter() - started)
                samples = count
        seconds = samples / synth.sample_rate
        out[name] = {
            "first_ms": 1000.0 * statistics.median(firsts),
            "rtf": statistics.median(totals) / max(seconds, 1e-9),
        }
    return out


def onnx_rtf(
    path: str | Path,
    texts: Sequence[str],
    threads: Sequence[int] = CPU_THREADS,
    *,
    int8: bool = False,
    repeats: int = 3,
    warmup: int = 1,
) -> dict[str, float] | str:
    """RTF of the ONNX graphs (``int8``: quantized) without the frontend, one sentence at a
    time: ``{"thread count": RTF}``; without onnxruntime or graphs, "n/a (reason)"."""
    try:
        from ..export.runtime import OnnxTTS, sentence_seed
    except ImportError as err:  # pragma: no cover - the runtime imports without dependencies
        return f"n/a ({err})"
    out: dict[str, float] = {}
    for count in threads:
        try:
            tts = OnnxTTS(path, int8=int8, threads=count)
        except ImportError:
            return "n/a (no onnxruntime)"
        except FileNotFoundError as err:
            return f"n/a ({err})"
        utts = [utt for text in texts for utt in tts.sentences(text)]

        def run(tts: Any = tts, utts: list[Utterance] = utts) -> int:
            samples = 0
            for utt in utts:
                plan = tts.plan(utt, seed=sentence_seed(0, utt.text))
                samples += len(tts.render(plan, 0, plan.frames))
            return samples

        seconds = run() / tts.sample_rate
        out[str(count)] = _median_time(run, repeats, warmup) / seconds
    return out


def baseline_rtf(system: Any, texts: Sequence[str], *, repeats: int = 3, warmup: int = 1) -> float:
    """RTF of another system (any object with ``speak(text)`` and ``sample_rate``) on the same
    texts, one at a time, with its frontend."""
    seconds = sum(len(system.speak(text)) for text in texts) / float(system.sample_rate)

    def run() -> None:
        for text in texts:
            system.speak(text)

    return _median_time(run, repeats, warmup) / max(seconds, 1e-9)


def machine_busy(load_limit: float = BUSY_LOAD, gpu_limit: float = BUSY_GPU) -> dict[str, Any]:
    """Whether the machine is busy: 1-minute CPU load average per core and GPU utilization
    (``nvidia-smi``, if present). ``{"busy": reason | None, "load": ..., "gpu_util": [...]}``."""
    import shutil
    import subprocess

    reasons: list[str] = []
    out: dict[str, Any] = {"busy": None, "load": None, "gpu_util": None}
    try:
        load = os.getloadavg()[0] / max(1, os.cpu_count() or 1)
        out["load"] = round(load, 3)
        if load > load_limit:
            reasons.append(f"CPU load {load:.2f} per core > {load_limit}")
    except (AttributeError, OSError):
        pass
    tool = shutil.which("nvidia-smi")
    if tool is not None:
        try:
            done = subprocess.run(
                [tool, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False,
            )  # fmt: skip
            util = [float(line) for line in done.stdout.split() if line.strip()]
            out["gpu_util"] = util
            if util and max(util) > gpu_limit:
                reasons.append(f"GPU utilization {max(util):.0f}% > {gpu_limit:.0f}%")
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    out["busy"] = "; ".join(reasons) or None
    return out


def profile_frontend(
    synth: Synthesizer, texts: Sequence[str], top: int = 15
) -> list[dict[str, Any]]:
    """cProfile of the frontend on ``texts`` (cold cache): ``top`` functions by cumulative time."""
    import cProfile
    import pstats

    _cold(synth)
    profiler = cProfile.Profile()
    profiler.enable()
    for text in texts:
        synth.sentences(text)
    profiler.disable()
    stats = pstats.Stats(profiler)
    rows = []
    for (file, line, name), (_, calls, _, cumulative, _) in stats.stats.items():  # type: ignore[attr-defined]
        rows.append({
            "function": f"{Path(file).name}:{line}({name})",
            "calls": int(calls),
            "cumulative_ms": 1000.0 * float(cumulative),
        })  # fmt: skip
    rows.sort(key=lambda row: row["cumulative_ms"], reverse=True)
    return rows[:top]


def _model_samples(synth: Synthesizer) -> list[str]:
    from ..frontend.samples import samples

    model = synth.cfg.model
    return samples(model.language, model.languages).texts


def benchmark(
    synth: Synthesizer,
    texts: Sequence[str] | None = None,
    *,
    threads: Sequence[int] = CPU_THREADS,
    batches: Sequence[int] = GPU_BATCHES,
    chunks: Sequence[int] = CHUNK_FRAMES,
    repeats: int = 3,
    warmup: int = 1,
    xrt_batches: Sequence[int] = XRT_BATCHES,
    onnx: str | Path | None = None,
    baseline: Any = None,
    profile: bool = False,
    compile: str = "off",
) -> dict[str, Any]:
    """All speed measurements of one model on ``texts`` (``None`` — the built-in sentences in the
    model's languages, ``frontend.samples``).

    Keys: ``cpu_rtf`` (per thread count), ``gpu_rtf`` (per batch, or "n/a (...)"),
    ``first_audio_ms`` (per chunk size), ``frontend_ms`` (per sentence), ``audio_seconds``,
    ``macs_per_s``, ``params`` (``count_parameters``), ``cpu_threads_available``,
    ``gpu_graph_rtf`` (like ``gpu_rtf``, CUDA-graph engine), ``xrt_texts`` (per batch, with
    the frontend), ``stream_long`` (``fixed``/``growing``: ``first_ms``, ``rtf``), ``machine``
    (``machine_busy``). With ``onnx`` also ``onnx_rtf`` and ``onnx_int8_rtf`` (per thread
    count), with ``baseline`` ``baseline_rtf``, with ``profile`` ``frontend_profile``.

    CPU RTF and time to first audio are always measured on the CPU: a non-CPU synthesizer
    (eval with ``--device cuda``) gives them a copy of the model, as ``gpu_rtf`` does for the
    GPU. Otherwise the main table column (CPU speed) would be empty for a run on a GPU server.
    """
    if texts is None:
        texts = _model_samples(synth)
    if synth.device.type == "cpu":
        cpu = synth
    else:
        cpu = Synthesizer(_copy(synth.model), "cpu", compile=compile)
    out: dict[str, Any] = {"machine": machine_busy(), "compile": compile}
    _cold(cpu)
    started = time.perf_counter()
    utts = [utt for text in texts for utt in cpu.sentences(text)]
    frontend = (time.perf_counter() - started) / max(1, len(utts))
    out |= {
        "frontend_ms": 1000.0 * frontend,
        "audio_seconds": _audio_seconds(cpu, utts, 1),
        "macs_per_s": float(estimate_macs(cpu.model)["total"]),
        "params": count_parameters(cpu.model),
        "cpu_threads_available": torch.get_num_threads(),
    }
    out["cpu_rtf"] = cpu_rtf(cpu, utts, threads, repeats=repeats, warmup=warmup)
    out["gpu_rtf"] = gpu_rtf(synth, utts, batches, repeats=repeats, warmup=warmup, compile=compile)
    out["gpu_graph_rtf"] = gpu_rtf(
        synth, utts, batches, repeats=repeats, warmup=warmup, engine="graph", compile=compile
    )
    out["first_audio_ms"] = _first_cold(cpu, texts, chunks, repeats=repeats, warmup=warmup)
    # batched xRT runs on the eval device (CUDA is where batch 16 is chosen), the rest on CPU
    native = synth if synth.device.type == "cuda" else cpu
    out["xrt_texts"] = xrt_texts(native, texts, xrt_batches, repeats=repeats, warmup=warmup)
    out["stream_long"] = stream_long(cpu, texts, repeats=repeats, warmup=warmup)
    if onnx is not None:
        out["onnx_rtf"] = onnx_rtf(onnx, texts, threads, repeats=repeats, warmup=warmup)
        out["onnx_int8_rtf"] = onnx_rtf(
            onnx, texts, threads, int8=True, repeats=repeats, warmup=warmup
        )
    if baseline is not None:
        out["baseline_rtf"] = baseline_rtf(baseline, texts, repeats=repeats, warmup=warmup)
    if profile:
        out["frontend_profile"] = profile_frontend(cpu, texts)
    return out


def _first_cold(
    synth: Synthesizer, texts: Sequence[str], chunks: Sequence[int], **options: Any
) -> dict[str, float]:
    """``first_audio_ms`` with a cold frontend cache: time to first audio includes the
    frontend of the first sentence."""
    cache = getattr(synth, "cache", None)
    size = None if cache is None else cache.size
    if cache is not None:
        cache.size = 0
    try:
        return first_audio_ms(synth, texts, chunks, **options)
    finally:
        if cache is not None and size is not None:
            cache.size = size


def main(argv: list[str] | None = None, baseline: Any = None) -> int:
    """CLI; ``baseline`` — another system to measure alongside (``baseline_rtf``)."""
    parser = argparse.ArgumentParser(prog="python -m vocula.eval.rtf", description="Vocula speed")
    parser.add_argument("--model", required=True,
                        help="checkpoint directory or Hub repository owner/name[/dir]")  # fmt: skip
    parser.add_argument(
        "--texts",
        type=Path,
        default=None,
        help="file: one phrase per line (default: built-in ones)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None, help="where to write the JSON")
    parser.add_argument("--device", default="cpu", help="synthesizer device (cuda: GPU)")
    parser.add_argument("--engine", choices=("eager", "graph"), default="eager")
    parser.add_argument(
        "--compile", choices=("off", "dsp", "full"), default="off", help="torch.compile"
    )
    parser.add_argument("--onnx", type=Path, default=None, help="export directory: RTF fp32/int8")
    parser.add_argument("--profile-frontend", action="store_true", help="cProfile the frontend")
    parser.add_argument("--force", action="store_true", help="measure even on a busy machine")
    args = parser.parse_args(argv)
    texts: Sequence[str] | None = None
    if args.texts is not None:
        lines = args.texts.read_text(encoding="utf-8").splitlines()
        texts = [line.strip() for line in lines if line.strip()]
    busy = machine_busy()["busy"]
    if busy and not args.force:
        print(f"machine is busy ({busy}): the measurement would be unfair; --force measures anyway")
        return 2
    synth = Synthesizer(
        resolve_source(args.model), args.device, engine=args.engine, compile=args.compile
    )
    report = benchmark(
        synth, texts, repeats=args.repeats, onnx=args.onnx, baseline=baseline,
        profile=args.profile_frontend, compile=args.compile,
    )  # fmt: skip
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
