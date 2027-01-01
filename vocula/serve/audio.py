"""Audio formats of the service: ``pcm``, ``wav`` and, through ffmpeg, the compressed ones."""

from __future__ import annotations

import asyncio
import shutil
import struct
import subprocess
from collections.abc import AsyncIterator

import numpy as np
from numpy.typing import NDArray

MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
_FFMPEG = {
    "mp3": ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "48k", "-f", "ogg"],
    "aac": ["-c:a", "aac", "-b:a", "96k", "-f", "adts"],
    "flac": ["-c:a", "flac", "-f", "flac"],
}


def pcm16(wave: NDArray[np.float32]) -> bytes:
    """``float32 [-1, 1]`` → s16le."""
    return (np.clip(wave, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


def wav_header(sample_rate: int, n_bytes: int | None = None) -> bytes:
    """16-bit mono wav header; ``n_bytes=None`` means unknown length (stream)."""
    data = 0xFFFFFFFF if n_bytes is None else n_bytes
    riff = 0xFFFFFFFF if n_bytes is None else 36 + n_bytes
    return (
        b"RIFF" + struct.pack("<I", riff) + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data" + struct.pack("<I", data)
    )  # fmt: skip


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


def _ffmpeg_args(fmt: str, sample_rate: int) -> list[str]:
    if fmt not in _FFMPEG:
        raise ValueError(f"unknown format {fmt!r}")
    if not has_ffmpeg():
        raise RuntimeError(f"format {fmt} needs ffmpeg (only wav and pcm are available)")
    # Without input probing ffmpeg buffers ~5 s of raw audio (analyzeduration) before it starts
    # encoding, and holds output in a 32 KB buffer (~2 s for 128k mp3): the stream would stall
    # until the end of a short sentence. The input format is given explicitly, so no probing.
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-probesize", "32", "-analyzeduration", "0", "-fflags", "+nobuffer",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
        *_FFMPEG[fmt], "-flush_packets", "1", "pipe:1",
    ]  # fmt: skip


def encode(wave: NDArray[np.float32], fmt: str, sample_rate: int) -> bytes:
    """Whole waveform → file bytes in format ``fmt``."""
    raw = pcm16(wave)
    if fmt == "pcm":
        return raw
    if fmt == "wav":
        return wav_header(sample_rate, len(raw)) + raw
    args = _ffmpeg_args(fmt, sample_rate)
    done = subprocess.run(args, input=raw, capture_output=True, check=False)
    if done.returncode:
        raise RuntimeError(f"ffmpeg: {done.stderr.decode(errors='replace')[-400:]}")
    return done.stdout


async def _spawn(fmt: str, sample_rate: int) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *_ffmpeg_args(fmt, sample_rate),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


class Encoders:
    """Pre-started ffmpeg processes for streams, ``size`` per format.

    A cold ffmpeg start takes ~80 ms to the first byte, while an already running process returns
    the first byte in ~4 ms. ``warm`` formats are ready at startup, the rest after the first
    request. A taken process is immediately replaced by a new one in the background. Runs in the
    service's event loop.
    """

    def __init__(self, sample_rate: int, size: int = 2, warm: tuple[str, ...] = ("mp3",)) -> None:
        self.sample_rate = sample_rate
        self.size = max(0, size)
        self.warm = warm
        self.idle: dict[str, list[asyncio.subprocess.Process]] = {}
        self._spawning: dict[str, int] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    async def _refill(self, fmt: str) -> None:
        idle = self.idle.setdefault(fmt, [])
        while len(idle) + self._spawning.get(fmt, 0) < self.size:
            self._spawning[fmt] = self._spawning.get(fmt, 0) + 1
            try:
                process = await _spawn(fmt, self.sample_rate)
            finally:
                self._spawning[fmt] -= 1
            idle.append(process)

    async def start(self) -> None:
        if self.size and has_ffmpeg():
            for fmt in self.warm:
                await self._refill(fmt)

    async def take(self, fmt: str) -> asyncio.subprocess.Process:
        """A ready ffmpeg process for ``fmt`` (or a new one if none is ready)."""
        if not self.size:
            return await _spawn(fmt, self.sample_rate)
        idle = self.idle.setdefault(fmt, [])
        process = None
        while idle and process is None:
            candidate = idle.pop(0)
            if candidate.returncode is None:
                process = candidate
        task = asyncio.create_task(self._refill(fmt))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return process or await _spawn(fmt, self.sample_rate)

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        for processes in self.idle.values():
            for process in processes:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        self.idle.clear()


async def encode_async(
    raw: bytes, fmt: str, sample_rate: int, encoders: Encoders | None = None
) -> bytes:
    """Whole s16le → file bytes in ``fmt`` via ffmpeg (from ``encoders`` if given)."""
    if encoders is not None and encoders.sample_rate == sample_rate:
        process = await encoders.take(fmt)
    else:
        process = await _spawn(fmt, sample_rate)
    out, error = await process.communicate(raw)
    if process.returncode:
        raise RuntimeError(f"ffmpeg: {error.decode(errors='replace')[-400:]}")
    return out


async def encode_stream(
    pieces: AsyncIterator[bytes],
    fmt: str,
    sample_rate: int,
    encoders: Encoders | None = None,
) -> AsyncIterator[bytes]:
    """s16le stream → byte stream in format ``fmt`` (for mp3 and others, as ffmpeg produces it;
    the process comes from ``encoders`` if given)."""
    if fmt == "pcm":
        async for piece in pieces:
            yield piece
        return
    if fmt == "wav":
        yield wav_header(sample_rate)
        async for piece in pieces:
            yield piece
        return
    if encoders is not None and encoders.sample_rate == sample_rate:
        process = await encoders.take(fmt)
    else:
        process = await _spawn(fmt, sample_rate)
    assert process.stdin is not None and process.stdout is not None

    async def feed() -> None:
        assert process.stdin is not None
        try:
            async for piece in pieces:
                process.stdin.write(piece)
                await process.stdin.drain()
        finally:
            process.stdin.close()

    feeder = asyncio.create_task(feed())
    try:
        while chunk := await process.stdout.read(16384):
            yield chunk
        await feeder  # propagate a synthesis error
        if await process.wait():
            error = await process.stderr.read() if process.stderr else b""
            raise RuntimeError(f"ffmpeg: {error.decode(errors='replace')[-400:]}")
    finally:
        if not feeder.done():
            feeder.cancel()
        if process.returncode is None:
            process.kill()
            await process.wait()
