"""Service processes: one (``WORKERS=1``) or several on one GPU."""

from __future__ import annotations

import logging
import os
import signal
import socket
from multiprocessing import get_context
from multiprocessing.connection import wait

log = logging.getLogger("vocula.serve")


def _logging(level: str, worker: int | None = None) -> None:
    tag = "" if worker is None else f"[{worker}] "
    logging.basicConfig(
        level=level.upper(), format=f"%(asctime)s %(levelname)s %(name)s: {tag}%(message)s"
    )


def serve(worker: int = 0, workers: int = 1) -> None:
    """One service process: model, warmup, uvicorn (with ``SO_REUSEPORT`` if there are several)."""
    import uvicorn

    from .app import create_app
    from .config import Settings
    from .engine import TTS

    settings = Settings.from_env()
    _logging(settings.log_level, worker if workers > 1 else None)
    tts = TTS(settings, worker=worker, workers=workers)
    if settings.warmup:
        log.info("warm-up: %.1f s", tts.warm())
    sockets = None
    if workers > 1:
        sock = socket.socket(socket.AF_INET6 if ":" in settings.host else socket.AF_INET)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind((settings.host, settings.port))
        sockets = [sock]
    # The loop is plain asyncio, not uvloop: uvloop starts subprocesses (stream ffmpeg) via
    # fork, which in a process with a CUDA model takes ~110 ms and stalls the whole event loop;
    # asyncio starts them via vfork/posix_spawn in ~0.5 ms.
    config = uvicorn.Config(
        create_app(tts), host=settings.host, port=settings.port,
        log_level=settings.log_level, loop="asyncio",
        timeout_graceful_shutdown=8,  # open streams are cut before docker kills (10 s)
    )  # fmt: skip
    # After a graceful stop uvicorn re-raises the captured SIGTERM/SIGINT with the handlers that
    # were installed before it started. With the default ones the process would die right there,
    # skipping ``tts.close()`` (the frontend pool), and exit with code 143. These handlers only
    # record the signal, so the process closes its resources and exits normally.
    received: list[int] = []
    previous = {
        sig: signal.signal(sig, lambda signum, _frame: received.append(signum))
        for sig in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        uvicorn.Server(config).run(sockets=sockets)
    finally:
        tts.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if received:
        log.info("stopped by signal %d", received[0])


def run(workers: int, level: str = "info") -> int:
    """``workers`` service processes; the exit code is that of the first to die."""
    if workers <= 1:
        serve()
        return 0
    _logging(level)
    context = get_context("spawn")
    processes = [
        context.Process(target=serve, args=(index, workers), name=f"vocula-serve-{index}")
        for index in range(workers)
    ]
    for process in processes:
        process.start()
    log.info("service processes: %d (pid %s)", workers, [p.pid for p in processes])

    requested: list[int] = []  # stop signal received by the parent

    def forward(signum: int) -> None:
        for process in processes:
            if process.is_alive() and process.pid is not None:
                os.kill(process.pid, signum)

    def stop(signum: int, _frame: object) -> None:
        requested.append(signum)
        forward(signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    ready = wait([process.sentinel for process in processes])
    dead = next(p for p in processes if p.sentinel in ready)
    dead.join()  # the sentinel closes slightly before the exit code is available
    forward(signal.SIGTERM)
    for process in processes:
        process.join(timeout=30)
        if process.is_alive():
            process.kill()
    if requested:  # stop requested: processes exit with 0 (``serve``)
        return 0
    log.error("process %s exited (code %s), the others were stopped", dead.name, dead.exitcode)
    return 1
