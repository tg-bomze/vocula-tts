"""Audio and per-frame features for ``vocula-prepare``: loading, F0, voicing, energy."""

from __future__ import annotations

import io
import math
import os
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import AudioConfig

FloatArray = NDArray[np.float32]

FEATURE_VERSION = 1  # +1 whenever features/*.npz content changes (see README.md)
LOG_FLOOR = 1e-5  # RMS floor under the log (log = -11.5)
PEAK_LIMIT = 0.99
ENERGY_WINDOW_HOPS = 4  # energy window = 4 frames (1024 samples, ~43 ms)
# Octave jump threshold: 0.45 in natural log = 7.8 semitones.
OCTAVE_TOLERANCE_ST = 0.45 * 12.0 / math.log(2.0)
MEDIAN_WINDOW = 5
F0_METHODS: tuple[str, ...] = ("pyin", "rmvpe")
RMVPE_RATE = 16000
RMVPE_FRAME_RATE = 100.0
RMVPE_ENV = "VOCULA_RMVPE_MODEL"
# Speech detection for edge trimming: 20 ms frames with a 10 ms step,
# speech is louder than max(p99 − 40 dB, −60 dB); digital silence is −100 dB.
EDGE_FRAME_SECONDS = 0.02
EDGE_HOP_SECONDS = 0.01
EDGE_FLOOR_DB = -100.0
EDGE_FADE_SECONDS = 0.01
# Thread-count variables that preparation workers set to 1 (``single_thread_worker``).
THREAD_ENV: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def acoustic_constants() -> dict[str, Any]:
    """Version and constants of the features code: part of the dataset's acoustic fingerprint."""
    return {
        "feature_version": FEATURE_VERSION,
        "peak_limit": PEAK_LIMIT,
        "log_floor": LOG_FLOOR,
        "energy_window_hops": ENERGY_WINDOW_HOPS,
    }


def single_thread_worker() -> None:
    """Worker process initializer: one thread per process.

    There are as many workers as cores; without this, pyin (numba) and RMVPE (torch on CPU)
    start their own thread pools in each worker and the machine drowns in oversubscription.
    Libraries read these variables on import, and they are imported lazily, after the
    initializer; an already loaded torch gets its thread count set directly.
    """
    for name in THREAD_ENV:
        os.environ[name] = "1"
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_num_threads(1)


# ============================================================================================
# Loading
# ============================================================================================


def decode_audio(source: bytes | bytearray | memoryview | str | Path) -> tuple[FloatArray, int]:
    """Read audio (FLAC/WAV bytes or a path) -> mono float32 and sample rate."""
    import soundfile as sf

    handle: Any = source if isinstance(source, (str, Path)) else io.BytesIO(bytes(source))
    wave, rate = sf.read(handle, dtype="float32", always_2d=True)
    return np.ascontiguousarray(wave.mean(axis=1, dtype=np.float32)), int(rate)


def resample(wave: NDArray[np.floating[Any]], source_rate: int, target_rate: int) -> FloatArray:
    """Polyphase resampling; unchanged if the rates are equal."""
    if source_rate == target_rate:
        return np.asarray(wave, dtype=np.float32)
    from scipy.signal import resample_poly

    factor = math.gcd(source_rate, target_rate)
    out = resample_poly(
        np.asarray(wave, dtype=np.float64), target_rate // factor, source_rate // factor
    )
    return np.asarray(out, dtype=np.float32)


def load_audio(source: bytes | bytearray | memoryview | str | Path, sample_rate: int) -> FloatArray:
    """Audio as mono float32 at ``sample_rate``; peak at most 0.99.

    ``ValueError`` for an empty, non-numeric or practically silent signal.
    """
    wave, rate = decode_audio(source)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError("empty or non-numeric signal")
    wave = resample(wave, rate, sample_rate)
    peak = float(np.max(np.abs(wave)))
    if peak > PEAK_LIMIT:
        wave = (wave * (PEAK_LIMIT / peak)).astype(np.float32)
    if float(np.sqrt(np.mean(np.square(wave, dtype=np.float64)))) < LOG_FLOOR:
        raise ValueError("signal is practically silent")
    return wave


def _edge_levels(samples: NDArray[np.floating[Any]], sample_rate: int) -> NDArray[np.float64]:
    """Level (dB) of 20 ms frames with a 10 ms step; digital silence is ``EDGE_FLOOR_DB``."""
    data = np.asarray(samples, dtype=np.float64)
    frame = max(1, round(EDGE_FRAME_SECONDS * sample_rate))
    hop = max(1, round(EDGE_HOP_SECONDS * sample_rate))
    if data.size < frame:
        data = np.pad(data, (0, frame - data.size))
    count = 1 + (data.size - frame) // hop
    total = np.concatenate(([0.0], np.cumsum(np.square(data))))
    starts = np.arange(count) * hop
    power = (total[starts + frame] - total[starts]) / frame
    floor = 10.0 ** (EDGE_FLOOR_DB / 10.0)
    return 10.0 * np.log10(np.maximum(power, floor))


def speech_bounds(
    samples: NDArray[np.floating[Any]],
    sample_rate: int,
    *,
    relative_db: float = 40.0,
    absolute_db: float = -60.0,
) -> tuple[float, float] | None:
    """Start and end of speech (seconds): the first and last frames louder than
    ``max(p99 − relative_db, absolute_db)``; ``None`` if there is no speech."""
    levels = _edge_levels(samples, sample_rate)
    loud = levels >= max(float(np.percentile(levels, 99)) - relative_db, absolute_db)
    if not loud.any():
        return None
    index = np.flatnonzero(loud)
    duration = len(samples) / sample_rate
    start = index[0] * EDGE_HOP_SECONDS
    end = min(duration, index[-1] * EDGE_HOP_SECONDS + EDGE_FRAME_SECONDS)
    return float(start), float(end)


def fit_edges(
    samples: NDArray[np.floating[Any]],
    sample_rate: int,
    pad: float,
    *,
    fade: float = EDGE_FADE_SECONDS,
) -> FloatArray:
    """Exactly ``pad`` seconds of silence at the edges: long edges are trimmed (with a short
    ramp so the cut does not click), short ones are zero-padded.

    Without edge silence the model learns clicks at ``<bos>``/``<eos>``, while long edges
    inflate the carrier pauses and waste batch frames. Edge zeros are digital silence, which
    the alignment silence detector excludes from the noise floor
    (``AlignmentSettings.digital_silence_db``).
    """
    data = np.asarray(samples, dtype=np.float32)
    bounds = speech_bounds(data, sample_rate)
    if bounds is None:
        return data.copy()
    margin = round(pad * sample_rate)
    first, last = int(bounds[0] * sample_rate), math.ceil(bounds[1] * sample_rate)
    start, end = max(0, first - margin), min(len(data), last + margin)
    body = data[start:end].copy()
    ramp = min(int(fade * sample_rate), len(body) // 2)
    if ramp > 0:
        window = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
        if start > 0:
            body[:ramp] *= window
        if end < len(data):
            body[-ramp:] *= window[::-1]
    lead = max(0, margin - (first - start))
    tail = max(0, margin - (end - last))
    return np.pad(body, (lead, tail)).astype(np.float32)


def frame_count(n_samples: int, hop: int) -> int:
    """Number of frames: ``ceil(N / hop)``."""
    return -(-int(n_samples) // hop)


def pad_to_frames(wave: NDArray[np.floating[Any]], hop: int) -> FloatArray:
    """Zero-pad to a whole number of frames."""
    target = frame_count(len(wave), hop) * hop
    return np.pad(np.asarray(wave, dtype=np.float32), (0, target - len(wave)))


# ============================================================================================
# Features
# ============================================================================================


def frame_rms(wave: NDArray[np.floating[Any]], hop: int, window: int) -> NDArray[np.float64]:
    """RMS in a rectangular ``window`` around each frame center, ``[F]``."""
    frames = len(wave) // hop
    half = window // 2
    padded = np.pad(np.asarray(wave, dtype=np.float64), (half, window - half))
    total = np.concatenate(([0.0], np.cumsum(np.square(padded))))
    # frame j's center in the source signal is j·hop + hop/2; after padding the window starts there
    starts = np.arange(frames) * hop + hop // 2
    return np.sqrt(np.maximum(total[starts + window] - total[starts], 0.0) / window)


def log_energy(wave: NDArray[np.floating[Any]], audio: AudioConfig) -> FloatArray:
    """Frame log-RMS energy (natural log, floor ``LOG_FLOOR``)."""
    rms = frame_rms(wave, audio.hop, ENERGY_WINDOW_HOPS * audio.hop)
    return np.log(np.maximum(rms, LOG_FLOOR)).astype(np.float32)


def warm_up(audio: AudioConfig, f0_method: str = "pyin") -> None:
    """Compile pyin's numba kernels once, in this process, before the worker pool starts.

    librosa caches the compiled kernels on disk (``__pycache__``). Many workers compiling them
    at once race on the cache files, and a worker that later loads a half-written entry dies
    with a segmentation fault (``BrokenProcessPool``); after a warm-up they only read it.
    """
    if f0_method != "pyin":
        return
    noise = np.random.default_rng(0).standard_normal(audio.sample_rate // 2).astype(np.float32)
    pitch_pyin(noise[: len(noise) // audio.hop * audio.hop] * 0.1, audio)


def pitch_pyin(
    wave: NDArray[np.floating[Any]], audio: AudioConfig
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """F0 (Hz, 0 on unvoiced frames) and voicing flag from pyin; ``wave`` is whole frames."""
    import librosa

    frames = len(wave) // audio.hop
    half = audio.hop // 2
    # half-frame shift: the librosa frame centered at j·hop lands on the center of our frame j
    shifted = np.concatenate((np.asarray(wave, dtype=np.float32)[half:], np.zeros(half, "f4")))
    f0, voiced, _ = librosa.pyin(
        shifted,
        fmin=audio.f0_min,
        fmax=audio.f0_max,
        sr=audio.sample_rate,
        frame_length=audio.mel_fft,
        hop_length=audio.hop,
        center=True,
        pad_mode="constant",
    )
    voiced = np.asarray(voiced[:frames], dtype=bool) & np.isfinite(f0[:frames])
    hz = np.where(voiced, np.nan_to_num(f0[:frames], nan=0.0), 0.0).astype(np.float32)
    return hz, voiced


@cache
def _rmvpe_model(path: str, device: str) -> Any:
    try:
        from rmvpe import RMVPE
    except ImportError as err:
        raise RuntimeError(
            "data.f0_method='rmvpe', but the rmvpe package is not installed; install it or "
            "set data.f0_method='pyin' back"
        ) from err
    return RMVPE(path, device=device)


def pitch_rmvpe(
    wave: NDArray[np.floating[Any]], audio: AudioConfig, device: str = "cpu"
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """F0 from RMVPE (optional dependency; weights in the ``VOCULA_RMVPE_MODEL`` variable).

    The RVC interface is expected: ``RMVPE(path, device=...).infer_from_audio(audio16k, thred)``
    gives F0 on a 100 Hz grid, 0 on unvoiced frames. Values are mapped to our grid by nearest
    neighbor: interpolating across a voicing boundary would invent nonexistent frequencies.
    """
    path = os.environ.get(RMVPE_ENV, "")
    if not path:
        raise RuntimeError(f"data.f0_method='rmvpe': set the weights path in {RMVPE_ENV}")
    model = _rmvpe_model(path, device)
    track = np.asarray(
        model.infer_from_audio(resample(wave, audio.sample_rate, RMVPE_RATE), thred=0.03),
        dtype=np.float32,
    ).reshape(-1)
    frames = len(wave) // audio.hop
    if not track.size:
        return np.zeros(frames, dtype=np.float32), np.zeros(frames, dtype=bool)
    centers = (np.arange(frames) + 0.5) * audio.hop / audio.sample_rate
    index = np.clip(np.rint(centers * RMVPE_FRAME_RATE).astype(np.int64), 0, track.size - 1)
    hz = track[index]
    voiced = (hz >= audio.f0_min) & (hz <= audio.f0_max)
    return np.where(voiced, hz, 0.0).astype(np.float32), voiced


def extract_features(
    wave: NDArray[np.floating[Any]], audio: AudioConfig, f0_method: str = "pyin"
) -> dict[str, np.ndarray]:
    """Per-frame features of a whole-frame wave: ``f0_hz``, ``voiced``, ``energy``."""
    if len(wave) % audio.hop:
        raise ValueError("wave must be padded to a whole number of frames")
    if f0_method == "pyin":
        f0_hz, voiced = pitch_pyin(wave, audio)
    elif f0_method == "rmvpe":
        f0_hz, voiced = pitch_rmvpe(wave, audio)
    else:
        raise ValueError(f"f0_method: {f0_method!r}; allowed {F0_METHODS}")
    return {"f0_hz": f0_hz, "voiced": voiced.astype(np.uint8), "energy": log_energy(wave, audio)}


def continuous_pitch(
    f0_hz: NDArray[np.floating[Any]],
    voiced: NDArray[Any],
    ref_hz: float,
    *,
    window: int = MEDIAN_WINDOW,
    tolerance_st: float = OCTAVE_TOLERANCE_ST,
) -> tuple[FloatArray, FloatArray]:
    """Continuous F0 in semitones relative to ``ref_hz`` and per-frame confidence, both ``[F]``.

    A voiced frame farther than ``tolerance_st`` from the running median (over consecutive
    voiced frames) is treated as an octave error and loses confidence. The contour is drawn
    linearly through untrusted and unvoiced frames and held constant beyond the end points.
    Without a single reliable frame the contour is zero (i.e., "at the speaker median").
    """
    hz = np.asarray(f0_hz, dtype=np.float64)
    is_voiced = (np.asarray(voiced) > 0.5) & (hz > 0.0)
    semitones = np.zeros(hz.shape[0], dtype=np.float64)
    semitones[is_voiced] = 12.0 * np.log2(hz[is_voiced] / ref_hz)
    trusted = is_voiced.copy()
    if int(is_voiced.sum()) >= 3:
        values = semitones[is_voiced]
        padded = np.pad(values, window // 2, mode="edge")
        median = np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
        trusted[np.flatnonzero(is_voiced)[np.abs(values - median) > tolerance_st]] = False
    index = np.flatnonzero(trusted)
    if not index.size:
        return np.zeros(hz.shape[0], dtype=np.float32), np.zeros(hz.shape[0], dtype=np.float32)
    curve = np.interp(np.arange(hz.shape[0]), index, semitones[index])
    return curve.astype(np.float32), trusted.astype(np.float32)


# ============================================================================================
# Features file
# ============================================================================================


def save_features(path: str | Path, wave: NDArray[np.floating[Any]], feats: dict[str, Any]) -> None:
    """Write ``.npz`` atomically: a partial file must not survive a process crash."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.rint(np.clip(np.asarray(wave, dtype=np.float64), -1.0, 1.0) * 32767.0)
    temp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    with temp.open("wb") as handle:
        np.savez(
            handle,
            wave=pcm.astype(np.int16),
            f0_hz=np.asarray(feats["f0_hz"], dtype=np.float32),
            voiced=np.asarray(feats["voiced"], dtype=np.uint8),
            energy=np.asarray(feats["energy"], dtype=np.float32),
        )
    os.replace(temp, target)


def load_features(path: str | Path, *, wave: bool = True) -> dict[str, np.ndarray]:
    """Read ``.npz``; ``wave=False`` reads only per-frame features (not the wave)."""
    keys = ("f0_hz", "voiced", "energy") + (("wave",) if wave else ())
    with np.load(Path(path)) as stored:
        return {key: stored[key] for key in keys}


def pcm_to_float(pcm: NDArray[np.int16]) -> FloatArray:
    return (pcm.astype(np.float32) / 32767.0).astype(np.float32)


@dataclass(frozen=True)
class ExtractJob:
    """A job for a worker process: one clip -> one features file."""

    key: str
    source: bytes | str  # audio bytes or a file path
    target: str
    audio: AudioConfig
    f0_method: str = "pyin"
    min_frames: int = 1
    max_frames: int = 1 << 30
    overwrite: bool = False
    edge_pad: float = 0.0  # > 0: trim/pad edge silence to this many seconds


def extract_to_file(job: ExtractJob) -> dict[str, Any]:
    """Compute and save a clip's features. Errors are returned as a string, not raised.

    An existing file is not recomputed (resume). Length is checked before pyin, the most
    expensive step here. The module does not pull in torch, so workers start quickly.
    """
    hop = job.audio.hop
    target = Path(job.target)
    if target.exists() and not job.overwrite:
        try:
            with np.load(target) as stored:
                frames = int(stored["f0_hz"].shape[0])
                intact = stored["wave"].shape[0] == frames * hop
            if intact:
                return {"key": job.key, "frames": frames, "cached": True, "error": None}
        except (OSError, ValueError, KeyError):
            pass  # corrupted file: recompute
    try:
        wave = load_audio(job.source, job.audio.sample_rate)
        if job.edge_pad > 0:
            wave = fit_edges(wave, job.audio.sample_rate, job.edge_pad)
        wave = pad_to_frames(wave, hop)
        frames = len(wave) // hop
        if not job.min_frames <= frames <= job.max_frames:
            reason = f"length: {frames} frames outside [{job.min_frames}, {job.max_frames}]"
            return {"key": job.key, "frames": frames, "cached": False, "error": reason}
        save_features(target, wave, extract_features(wave, job.audio, job.f0_method))
    except (ValueError, RuntimeError, OSError) as err:
        reason = f"{type(err).__name__}: {err}"
        return {"key": job.key, "frames": 0, "cached": False, "error": reason}
    return {"key": job.key, "frames": frames, "cached": False, "error": None}
