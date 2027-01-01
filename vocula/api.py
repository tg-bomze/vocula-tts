"""Simple inference from code: one entry point over the torch and ONNX runtimes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from numpy.typing import NDArray

from .hub import resolve_source

BACKENDS = ("auto", "torch", "onnx")
CHECKPOINT_FILES = ("meta.json", "model.safetensors")
EXPORT_FILES = ("vocula.json", "tsss.json")  # the second one: exports made under the old name


def model_kinds(path: str | Path) -> list[str]:
    """Runtimes a model directory can be loaded by: ``"torch"`` (checkpoint), ``"onnx"``
    (export); both if the directory holds both."""
    root = Path(path)
    kinds = []
    if all((root / name).is_file() for name in CHECKPOINT_FILES):
        kinds.append("torch")
    if any((root / name).is_file() for name in EXPORT_FILES):
        kinds.append("onnx")
    return kinds


class Vocula:
    """Text → speech with a trained model; build it with ``Vocula.load``.

    ``speak`` returns the whole waveform, ``stream`` yields it in chunks (the joined chunks equal
    ``speak`` up to rounding), ``save`` writes a 16-bit wav. ``voice`` is a speaker name or
    index (``voices``; ``None`` — the first one). Other options go to the runtime unchanged:
    ``stressed``, ``stress_mode``, ``seed``, ``temperature``, ``speed``, ``controls``,
    ``shift``, ``pause_seconds``, ``focus``, ``focus_strength`` (both runtimes) and, for the
    torch runtime, ``batch_size`` and the like (see ``Synthesizer.speak`` and
    ``OnnxTTS.stream``).
    """

    def __init__(self, runtime: Any, backend: str, path: Path) -> None:
        self.runtime = runtime
        self.backend = backend
        self.path = path
        self.sample_rate = int(runtime.sample_rate)

    @classmethod
    def load(
        cls,
        source: str | Path,
        *,
        device: str = "cpu",
        backend: str = "auto",
        revision: str | None = None,
        token: str | bool | None = None,
        int8: bool = False,
        threads: int = 0,
        **options: Any,
    ) -> Vocula:
        """Load a model from a directory or the Hub (``resolve_source``).

        ``backend``: ``"auto"`` — torch for a checkpoint, ONNX for an export (a directory with
        both is loaded by torch), or ``"torch"``/``"onnx"`` explicitly. ``device`` is the torch
        device; for ONNX, ``"cuda"`` puts the CUDA execution provider first. ``int8`` and
        ``threads`` are ONNX only (quantized graphs, onnxruntime threads). ``options`` go to
        the runtime constructor (``Synthesizer``: ``homographs`` — off unless a language is
        named, ``"ru"`` or ``{"ru": "large"}``, ``userdict``,
        ``engine``, ``compile``, ``enhance``...; ``OnnxTTS``: ``homographs``, ``userdict``,
        ``check_frontend``...).
        """
        if backend not in BACKENDS:
            raise ValueError(f"backend {backend!r}; available: {BACKENDS}")
        path = resolve_source(source, revision=revision, token=token)
        kinds = model_kinds(path)
        if not kinds:
            raise FileNotFoundError(
                f"{path}: neither a checkpoint ({' + '.join(CHECKPOINT_FILES)}) nor an export "
                f"({EXPORT_FILES[0]})"
            )
        chosen = kinds[0] if backend == "auto" else backend
        if chosen not in kinds:
            raise ValueError(f"{path}: no {chosen} model here (found: {', '.join(kinds)})")
        if chosen == "torch":
            if int8 or threads:
                raise ValueError("int8 and threads are ONNX options (backend='onnx')")
            from .infer import Synthesizer

            return cls(Synthesizer(path, device, **options), "torch", path)
        from .export.runtime import OnnxTTS

        providers = options.pop("providers", None)
        if providers is None and str(device).startswith("cuda"):
            providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
        runtime = OnnxTTS(path, int8=int8, threads=threads, providers=providers, **options)
        return cls(runtime, "onnx", path)

    @property
    def voices(self) -> list[str]:
        """Speaker names, in index order."""
        if self.backend == "torch":
            return list(self.runtime.cfg.model.speakers)
        return list(self.runtime.text["speakers"])

    def speak(self, text: str, *, voice: str | int | None = None, **options: Any) -> NDArray[Any]:
        """Text of any length → waveform ``float32 [N]`` at ``sample_rate``."""
        speaker = 0 if voice is None else voice
        if self.backend == "torch":
            return self.runtime.speak(text, speaker=speaker, **options)
        return self.runtime.synthesize(text, speaker=speaker, **options)

    def stream(
        self,
        text: str,
        *,
        voice: str | int | None = None,
        chunk_frames: int = 32,
        **options: Any,
    ) -> Iterator[NDArray[Any]]:
        """Same as ``speak``, in chunks of ``chunk_frames`` frames (silence between sentences
        comes as its own chunk)."""
        speaker = 0 if voice is None else voice
        return self.runtime.stream(text, chunk_frames, speaker=speaker, **options)

    def save(
        self,
        text: str,
        path: str | Path,
        *,
        voice: str | int | None = None,
        stream: bool = False,
        **options: Any,
    ) -> Path:
        """Synthesize ``text`` into a 16-bit wav. ``stream=True`` writes chunks as they come
        (long texts: the whole waveform is never held in memory; the file is removed on error).
        """
        from .infer import write_wav, write_wav_stream

        target = Path(path)
        if stream:
            target.parent.mkdir(parents=True, exist_ok=True)
            write_wav_stream(target, self.stream(text, voice=voice, **options), self.sample_rate)
        else:
            write_wav(target, self.speak(text, voice=voice, **options), self.sample_rate)
        return target

    def close(self) -> None:
        """Release the runtime's resources (frontend processes of the torch runtime)."""
        close = getattr(self.runtime, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> Vocula:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Vocula(path={str(self.path)!r}, backend={self.backend!r}, voices={self.voices})"
