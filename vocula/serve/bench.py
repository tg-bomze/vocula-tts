"""Black-box service check: a single request, a stream (time to first byte) and a load test."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

Result = tuple[float, float, float]  # latency, audio seconds, time to first byte


def _request(url: str, key: str | None, body: dict) -> urllib.request.Request:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return urllib.request.Request(
        url + "/v1/audio/speech", json.dumps(body).encode(), headers, method="POST"
    )


def speech(url: str, key: str | None, body: dict) -> tuple[bytes, float, dict]:
    started = time.perf_counter()
    with urllib.request.urlopen(_request(url, key, body), timeout=300) as reply:
        data = reply.read()
        headers = {key.lower(): value for key, value in reply.headers.items()}
    return data, time.perf_counter() - started, headers


def first_byte(url: str, key: str | None, body: dict) -> tuple[float, float, int]:
    """Stream: (time to first byte, total time, bytes)."""
    started = time.perf_counter()
    with urllib.request.urlopen(_request(url, key, body), timeout=300) as reply:
        first = reply.read(1)
        ttfb = time.perf_counter() - started
        size = len(first) + len(reply.read())
    return ttfb, time.perf_counter() - started, size


async def _load_async(
    url: str, key: str | None, base: dict, jobs: list[str], workers: int
) -> tuple[list[Result], list[str], float, float]:
    """Requests ``jobs`` over ``workers`` connections → (results, errors, start, end)."""
    import asyncio

    import httpx

    headers = {"Authorization": f"Bearer {key}"} if key else {}
    limits = httpx.Limits(max_connections=workers, max_keepalive_connections=workers)
    results: list[Result] = []
    errors: list[str] = []
    queue: asyncio.Queue[str] = asyncio.Queue()
    for text in jobs:
        queue.put_nowait(text)
    async with httpx.AsyncClient(limits=limits, timeout=300, headers=headers) as client:

        async def worker() -> None:
            while not queue.empty():
                text = queue.get_nowait()
                started = time.perf_counter()
                body = base | {"input": text, "response_format": "pcm"}
                first, size = 0.0, 0
                async with client.stream("POST", url + "/v1/audio/speech", json=body) as reply:
                    if reply.status_code != 200:
                        errors.append(f"{reply.status_code} {text[:60]!r}")
                        continue
                    async for part in reply.aiter_raw():
                        first = first or time.perf_counter() - started
                        size += len(part)
                results.append((time.perf_counter() - started, size / 2 / 24000, first))

        started = time.time()
        await asyncio.gather(*(worker() for _ in range(workers)))
        finished = time.time()
    return results, errors, started, finished


def _load_process(task: tuple) -> tuple[list[Result], list[str], float, float]:
    import asyncio

    return asyncio.run(_load_async(*task))


def load(url: str, key: str | None, base: dict, jobs: list[str], workers: int, procs: int) -> str:
    """Load from ``procs`` processes (each with its own async client): a single httpx process
    saturates its core already at ~64 connections and would measure the client, not the service."""
    procs = max(1, min(procs, workers))
    tasks = [
        (url, key, base, jobs[i::procs], workers // procs + (i < workers % procs))
        for i in range(procs)
    ]
    if procs == 1:
        parts = [_load_process(tasks[0])]
    else:
        from multiprocessing import get_context

        with get_context("spawn").Pool(procs) as pool:
            parts = pool.map(_load_process, tasks)
    results = [r for part in parts for r in part[0]]
    errors = [e for part in parts for e in part[1]]
    wall = max(part[3] for part in parts) - min(part[2] for part in parts)
    return _report(workers, results, errors, wall, stream="stream_format" in base)


def _report(
    workers: int, results: list[Result], errors: list[str], wall: float, stream: bool = False
) -> str:
    if not results:
        return f"concurrency {workers:3d}: all requests failed: {errors[0] if errors else ''}"
    latency = sorted(r[0] for r in results)
    first = sorted(r[2] for r in results)
    audio = sum(r[1] for r in results)
    return (
        f"concurrency {workers:3d}: {len(results) / wall:6.1f} req/s, xRT {audio / wall:7.0f}, "
        f"latency p50 {1e3 * statistics.median(latency):6.0f} ms, "
        f"p95 {1e3 * latency[int(0.95 * (len(latency) - 1))]:6.0f} ms"
        + (
            f", first byte p50 {1e3 * statistics.median(first):6.0f} ms, "
            f"p95 {1e3 * first[int(0.95 * (len(first) - 1))]:6.0f} ms"
            if stream
            else ""
        )
        + (f", errors {len(errors)}: {errors[0]}" if errors else "")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vocula.serve.bench", description="Check a running service and measure its speed"
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default=None)
    parser.add_argument("--voice", default=None)
    parser.add_argument("--format", default="mp3")
    parser.add_argument(
        "--texts",
        type=Path,
        default=None,
        help="phrases, one per line (default: built-in ones in the language of the model)",
    )
    parser.add_argument(
        "--language", default=None, help="text language code (default: the one of the model)"
    )
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument(
        "--stream", action="store_true", help="load with streams: also time to first byte"
    )
    parser.add_argument(
        "--procs", type=int, default=4, help="client processes for load (with httpx)"
    )
    parser.add_argument("--out", type=Path, default=None, help="save a sample response")
    args = parser.parse_args(argv)
    url = args.url.rstrip("/")
    with urllib.request.urlopen(url + "/health", timeout=10) as reply:
        health = json.loads(reply.read())
    print("health:", json.dumps(health, ensure_ascii=False)[:600])

    if args.texts:
        lines = args.texts.read_text("utf-8").splitlines()
        texts = [line.split("\t")[0] for line in lines if line.strip()]
        if not texts:
            parser.error(f"--texts: no phrases in {args.texts}")
    else:
        from ..frontend.samples import samples

        language = args.language or health.get("language", "auto")
        texts = samples(language, health.get("languages")).texts
    base = {"model": "vocula", "response_format": args.format}
    if args.voice:
        base["voice"] = args.voice
    if args.language:
        base["language"] = args.language

    data, spent, headers = speech(url, args.key, base | {"input": texts[0]})
    print(f"single request: {len(data)} bytes, {1e3 * spent:.0f} ms, audio "
          f"{headers.get('x-audio-duration')} s, voice {headers.get('x-voice')}")  # fmt: skip
    if args.out:
        args.out.write_bytes(data)
        print("sample:", args.out)
    long_text = " ".join(texts[:20])
    for fmt in ("pcm", args.format):
        ttfb, total, size = first_byte(
            url, args.key, base | {"input": long_text, "stream_format": "audio",
                                   "response_format": fmt})  # fmt: skip
        print(f"stream {fmt}: first byte {1e3 * ttfb:.0f} ms, total {1e3 * total:.0f} ms, "
              f"{size} bytes ({len(long_text)} chars)")  # fmt: skip

    try:
        import httpx  # noqa: F401
    except ImportError:
        httpx_ok = False
        if args.stream:
            parser.error("--stream needs httpx")
    else:
        httpx_ok = True
    for workers in args.concurrency:
        jobs = [texts[i % len(texts)] for i in range(args.requests)]
        if httpx_ok:
            streams = {"stream_format": "audio"} if args.stream else {}
            print(load(url, args.key, base | streams, jobs, workers, args.procs))
            continue
        pcm = base | {"response_format": "pcm"}

        errors: list[str] = []

        def one(text: str, pcm: dict = pcm, errors: list[str] = errors) -> Result | None:
            try:
                data, spent, _ = speech(url, args.key, pcm | {"input": text})
            except urllib.error.HTTPError as error:
                errors.append(f"{error.code} {text[:60]!r}: {error.read()[:200]!r}")
                return None
            return spent, len(data) / 2 / 24000, spent

        started = time.perf_counter()
        with ThreadPoolExecutor(workers) as pool:
            results = [r for r in pool.map(one, jobs) if r is not None]
        print(_report(workers, results, errors, time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
