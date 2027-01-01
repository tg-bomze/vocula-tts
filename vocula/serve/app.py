"""HTTP API compatible with OpenAI ``POST /v1/audio/speech``."""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from ..lang.ru import NothingToPronounce
from . import audio
from .engine import TTS, Options
from .guard import Guard

log = logging.getLogger("vocula.serve")
MODEL_ID = "vocula"


class SpeechRequest(BaseModel):
    model: str = MODEL_ID
    input: str
    voice: str | int | dict[str, Any] | None = None
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    instructions: str | None = None
    stream_format: Literal["audio", "sse"] | None = None
    # Vocula extensions
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    seed: int = 0
    controls: dict[str, float] | None = None
    stressed: bool = False
    stress_mode: Literal["dict", "none", "lite"] = "lite"
    focus: bool = True
    language: str = "auto"


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": kind, "param": None, "code": None}}, status
    )


def create_app(tts: TTS) -> FastAPI:
    settings = tts.settings
    encoders = audio.Encoders(tts.sample_rate, size=settings.stream_encoders)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await encoders.start()
        try:
            yield
        finally:
            await encoders.close()

    app = FastAPI(title="Vocula TTS", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        Guard,
        api_key=settings.api_key,
        max_body=settings.max_body_bytes,
        max_requests=settings.max_requests,
        error=_error,
    )

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, error: HTTPException) -> JSONResponse:
        return _error(error.status_code, str(error.detail))

    def options(body: SpeechRequest) -> Options:
        languages = tts.synth.cfg.model.languages
        if body.language != "auto" and body.language not in languages:
            known = ", ".join(languages)
            raise HTTPException(400, f"no language {body.language!r}; the model knows {known}")
        voice = body.voice.get("id") if isinstance(body.voice, dict) else body.voice
        try:
            speaker = tts.voice_index(voice)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return Options(
            speaker=speaker,
            speed=body.speed,
            temperature=body.temperature,
            seed=body.seed,
            controls=body.controls,
            stressed=body.stressed,
            stress_mode=body.stress_mode,
            focus=body.focus,
            language=body.language,
        )

    @app.get("/health")
    async def health(response: Response) -> dict[str, Any]:
        info = tts.health()
        if info["status"] != "ok":
            response.status_code = 503
        return info

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [_model_card()]}

    @app.get("/v1/models/{model_id}")
    async def model(model_id: str) -> dict[str, Any]:
        return _model_card() | {"id": model_id}

    @app.get("/v1/audio/voices")
    async def voices() -> dict[str, Any]:
        return {
            "default": tts.voices[tts.default_voice],
            "voices": [{"id": name, "index": i} for i, name in enumerate(tts.voices)],
        }

    def _model_card() -> dict[str, Any]:
        return {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "vocula"}

    @app.post("/v1/audio/speech")
    async def speech(body: SpeechRequest) -> Response:
        text = body.input
        if not text or not text.strip():
            raise HTTPException(400, "input is empty")
        streaming = body.stream_format is not None
        limit = settings.max_stream_chars if streaming else settings.max_input_chars
        if len(text) > limit:
            raise HTTPException(400, f"input is longer than {limit} characters")
        fmt = body.response_format
        if fmt not in ("wav", "pcm") and not audio.has_ffmpeg():
            raise HTTPException(400, f"format {fmt} is not available (no ffmpeg): wav or pcm")
        opts = options(body)
        rate = tts.sample_rate
        if not streaming:
            started = time.perf_counter()
            try:
                wave = await run_in_threadpool(tts.speak, text, opts)
            except (NothingToPronounce, ValueError) as error:
                raise HTTPException(400, str(error)) from error
            if fmt in ("pcm", "wav"):
                data = await run_in_threadpool(audio.encode, wave, fmt, rate)
            else:  # ffmpeg from the pool: saves ~80 ms of startup
                raw = await run_in_threadpool(audio.pcm16, wave)
                data = await audio.encode_async(raw, fmt, rate, encoders)
            seconds, spent = len(wave) / rate, time.perf_counter() - started
            log.info(
                "speech: %d chars, %.2f s of audio in %.0f ms (xRT %.0f), %s, voice %s",
                len(text), seconds, 1e3 * spent, seconds / max(spent, 1e-9), fmt,
                tts.voices[opts.speaker],
            )  # fmt: skip
            headers = {"X-Audio-Duration": f"{seconds:.3f}", "X-Voice": tts.voices[opts.speaker]}
            return Response(data, media_type=audio.MEDIA_TYPES[fmt], headers=headers)

        chunks = tts.stream(text, opts)
        try:  # first chunk before the response: text errors become 400, not a broken stream
            first = await run_in_threadpool(next, chunks, None)
        except (NothingToPronounce, ValueError) as error:
            raise HTTPException(400, str(error)) from error

        async def pcm() -> AsyncIterator[bytes]:
            if first is not None:
                yield audio.pcm16(first)
            async for chunk in iterate_in_threadpool(chunks):
                yield audio.pcm16(chunk)

        async def logged(pieces: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
            try:
                async for piece in pieces:
                    yield piece
            except Exception:  # raised again: the connection is cut, not closed as if complete
                log.exception("stream failed")
                raise

        encoded = logged(audio.encode_stream(pcm(), fmt, rate, encoders))
        headers = {"X-Voice": tts.voices[opts.speaker]}
        if body.stream_format == "audio":
            return StreamingResponse(encoded, media_type=audio.MEDIA_TYPES[fmt], headers=headers)

        async def events() -> AsyncIterator[bytes]:
            total = 0
            try:
                async for piece in encoded:
                    total += len(piece)
                    audio64 = base64.b64encode(piece).decode()
                    delta = {"type": "speech.audio.delta", "audio": audio64}
                    yield f"data: {json.dumps(delta)}\n\n".encode()
            except Exception:  # logged above; the client gets an event instead of "done"
                failure = {"message": "synthesis failed", "type": "server_error"}
                yield f"data: {json.dumps({'type': 'error', 'error': failure})}\n\n".encode()
                return
            usage = {"input_tokens": len(text), "output_tokens": total, "total_tokens": 0}
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            done = {"type": "speech.audio.done", "usage": usage}
            yield f"data: {json.dumps(done)}\n\n".encode()

        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)

    return app
