"""Service settings from the environment (``serve/.env`` in docker)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..checkpoint import META
from ..hub import is_hub_source, resolve_source


def _bool(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int(value: str | None, default: int | None) -> int | None:
    if value is None or value.strip() == "" or value.strip().lower() == "auto":
        return default
    return int(value)


def _gpu_memory_gb() -> float | None:
    """Memory of the first GPU via ``nvidia-smi`` (without initializing CUDA in this process)."""
    import shutil
    import subprocess

    if shutil.which("nvidia-smi") is None:
        return None
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        return float(done.stdout.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _sizes(value: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None or value.strip() in {"", "auto"}:
        return default
    return tuple(int(part) for part in value.replace(" ", "").split(",") if part)


@dataclass(frozen=True)
class Settings:
    """``MODEL_PATH`` — base model checkpoint (``deploy-ema``): a directory or a Hugging Face
    repository ``owner/name[/dir][@revision]``, downloaded at start; ``ADAPTER_PATH`` — voice
    adapter, the same way (full or compact, ``vocula-adapter``); empty, or a directory
    without ``meta.json``, means no adapter."""

    model_path: Path
    adapter_path: Path | None = None
    model_name: str = ""  # MODEL_PATH as given (for /health and the log)
    device: str = "auto"  # auto | cuda | cpu
    engine: str = "auto"  # auto (graph) | graph | eager
    compile: str = "auto"  # auto (GPU: full, CPU: off) | off | dsp | full
    workers: int | None = None  # service processes on one GPU (None — auto)
    frontend_workers: int | None = None  # None — auto: min(4, cores − 1) on GPU, 0 on CPU
    frontend_cache: int = 4096
    batch_size: int | None = None  # None — the engine's largest bucket (32)
    graph_buckets: str = "coarse"  # coarse | fine: CUDA graph shape buckets
    max_graphs: int = 1024  # limit on the number of graphs in the engine cache
    graph_batches: tuple[int, ...] = (1, 2, 4, 8, 16, 32)  # graph batch buckets
    frame_growth: float = 1.25  # frame buckets are geometric (1 — multiples of the step)
    max_batch_frames: int = 8192  # rows × frames in one frame-stage run (0 — no limit)
    batch_window_ms: float = 0.0  # wait for requests to batch (0 — take only those waiting)
    max_input_chars: int = 20000  # text limit for a non-streaming request
    max_stream_chars: int = 200000
    max_requests: int = 512  # synthesis requests at once per service process (0 — no limit)
    api_key: str | None = None
    default_voice: str | None = None
    strict_voice: bool = False  # unknown voice is a 400 error rather than the default voice
    homographs: str | None = None  # None — off (``vocula.homograph.choice``)
    lexicon: Path | None = None  # pronunciation dictionary (``vocula.frontend.userdict``)
    enhance: bool = False
    pitch_smoothing: int | None = None
    text_passes: int | None = None  # None — as in the checkpoint (``ModelConfig.text_passes``)
    torch_threads: int = 0  # torch threads on CPU (0 — ``infer.limit_threads``)
    stream_chunk_frames: int = 16  # first stream chunk: 16 frames ≈ 0.17 s
    stream_chunk_growth: float = 2.0
    stream_max_chunk_frames: int = 256
    stream_encoders: int = 2  # pre-started ffmpeg per format (first mp3 byte without ~80 ms)
    warmup: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)
        model = env.get("MODEL_PATH", "").strip()
        if not model:
            raise ValueError("MODEL_PATH is not set: a checkpoint directory or a Hub repository")
        adapter = env.get("ADAPTER_PATH", "").strip()
        name = model
        if is_hub_source(model):
            model = str(resolve_source(model))
        if adapter and is_hub_source(adapter):
            adapter = str(resolve_source(adapter))
        adapter_path = Path(adapter) if adapter and (Path(adapter) / META).is_file() else None
        if adapter and adapter_path is None and not Path(adapter).is_dir():
            raise ValueError(f"ADAPTER_PATH={adapter}: no such directory")
        get = env.get
        lexicon = (get("LEXICON") or "").strip()
        if lexicon and not Path(lexicon).is_file():
            raise ValueError(f"LEXICON={lexicon}: no such file")
        return cls(
            model_path=Path(model),
            model_name=name,
            adapter_path=adapter_path,
            device=(get("DEVICE") or "auto").strip().lower(),
            engine=(get("ENGINE") or "auto").strip().lower(),
            compile=(get("COMPILE") or "auto").strip().lower(),
            workers=_int(get("WORKERS"), None),
            frontend_workers=_int(get("FRONTEND_WORKERS"), None),
            frontend_cache=_int(get("FRONTEND_CACHE"), 4096) or 0,
            batch_size=_int(get("BATCH_SIZE"), None),
            graph_buckets=(get("GRAPH_BUCKETS") or "coarse").strip().lower(),
            max_graphs=_int(get("MAX_GRAPHS"), 1024) or 1024,
            graph_batches=_sizes(get("GRAPH_BATCHES"), (1, 2, 4, 8, 16, 32)),
            frame_growth=float(get("FRAME_GROWTH") or 1.25),
            max_batch_frames=_int(get("MAX_BATCH_FRAMES"), 8192) or 0,
            batch_window_ms=float(get("BATCH_WINDOW_MS") or 0),
            max_input_chars=_int(get("MAX_INPUT_CHARS"), 20000) or 20000,
            max_stream_chars=_int(get("MAX_STREAM_CHARS"), 200000) or 200000,
            max_requests=max(0, _int(get("MAX_REQUESTS"), 512) or 0),
            api_key=(get("API_KEY") or "").strip() or None,
            default_voice=(get("DEFAULT_VOICE") or "").strip() or None,
            strict_voice=_bool(get("STRICT_VOICE"), False),
            homographs=(get("VOCULA_HOMOGRAPHS") or "").strip() or None,
            lexicon=Path(lexicon) if lexicon else None,
            enhance=_bool(get("ENHANCE"), False),
            pitch_smoothing=_int(get("PITCH_SMOOTHING"), None),
            text_passes=_int(get("TEXT_PASSES"), None),
            torch_threads=_int(get("TORCH_THREADS"), 0) or 0,
            stream_chunk_frames=_int(get("STREAM_CHUNK_FRAMES"), 16) or 16,
            stream_chunk_growth=float(get("STREAM_CHUNK_GROWTH") or 2.0),
            stream_max_chunk_frames=_int(get("STREAM_MAX_CHUNK_FRAMES"), 256) or 256,
            stream_encoders=_int(get("STREAM_ENCODERS"), 2) or 0,
            warmup=_bool(get("WARMUP"), True),
            host=(get("HOST") or "127.0.0.1").strip(),
            port=_int(get("PORT"), 8000) or 8000,
            log_level=(get("LOG_LEVEL") or "info").strip().lower(),
        )

    @property
    def max_body_bytes(self) -> int:
        """Largest request body: the longest text with every character escaped (``\\uXXXX``,
        a pair of them for a character like an emoji) and room for the other fields."""
        return 12 * max(self.max_input_chars, self.max_stream_chars) + 65536

    def resolve_device(self) -> str:
        """``auto`` — CUDA if available, otherwise CPU."""
        import torch

        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DEVICE=cuda, but CUDA is not available")
        if self.device not in {"cuda", "cpu"}:
            raise ValueError(f"DEVICE={self.device!r}: auto, cuda or cpu")
        return self.device

    def resolve_engine(self, device: str) -> str:
        """``auto`` — the graph engine (on CPU it runs without capture, same audio)."""
        return "graph" if self.engine == "auto" else self.engine

    def resolve_compile(self, device: str) -> str:
        """``auto``: ``full`` on GPU (+20–35% throughput, less GPU memory; the first start
        compiles for ~7–15 min, later ones take kernels from the cache), ``off`` on CPU."""
        if self.compile == "auto":
            return "full" if device == "cuda" else "off"
        return self.compile

    def resolve_workers(self, device: str) -> int:
        """Service processes. ``auto``: one on CPU (the fastest for single requests; under load
        one per core with ``TORCH_THREADS=1`` gives 6 times the throughput); on GPU one per
        5 cores, at most 3 and at most one per 4 GB of GPU memory.

        Under load a process takes ~1.2 cores plus its frontend processes, ~2.5 GB of GPU memory
        and ~3 GB of RAM. On 16 cores and an RTX 4090 with short requests: 1 process — 290 req/s,
        2 — 500, 3 — 640, 4 — 660 (CPU-bound); single-request latency does not depend on the
        number of processes.
        """
        if self.workers is not None:
            return max(1, self.workers)
        if device != "cuda":
            return 1
        count = max(1, min(3, (os.cpu_count() or 1) // 5))
        memory = _gpu_memory_gb()
        return count if memory is None else max(1, min(count, int(memory // 4)))

    def resolve_frontend_workers(self, device: str) -> int:
        """Frontend processes per service process: on GPU the frontend is the bottleneck (up to
        ~2× text xRT); cores are shared between service processes."""
        if self.frontend_workers is not None:
            return max(0, self.frontend_workers)
        if device != "cuda":
            return 0
        share = ((os.cpu_count() or 1) - 1) // self.resolve_workers(device)
        return max(1, min(4, share - 1))
