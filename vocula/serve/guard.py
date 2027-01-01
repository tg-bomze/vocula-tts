"""Key, body size and load checks before a request reaches the application."""

from __future__ import annotations

import hmac
from collections.abc import Callable

from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

PREFIX = "/v1/"  # everything else (/health, the generated documentation) is open
SPEECH = "/v1/audio/speech"


class Guard:
    """ASGI middleware. It works on the raw messages: answers pass through unbuffered.

    ``error(status, message, type)`` builds an answer in the format of the API.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        api_key: str | None,
        max_body: int,
        max_requests: int,
        error: Callable[[int, str, str], Response],
    ) -> None:
        self.app = app
        self.expected = None if api_key is None else f"Bearer {api_key}".encode()
        self.max_body = max_body
        self.max_requests = max_requests  # 0 — no limit
        self.error = error
        self.active = 0  # synthesis requests in progress; only the event loop changes it

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(PREFIX):
            await self.app(scope, receive, send)
            return
        if self.expected is not None and not hmac.compare_digest(
            _header(scope, b"authorization"), self.expected
        ):
            refusal = self.error(401, "invalid API key", "authentication_error")
            await refusal(scope, receive, send)
            return
        if scope["path"] != SPEECH:
            await self._checked(scope, receive, send)
            return
        if self.max_requests and self.active >= self.max_requests:
            refusal = self.error(503, "too many requests at once, try again later", "server_error")
            refusal.headers["Retry-After"] = "1"
            await refusal(scope, receive, send)
            return
        self.active += 1
        try:  # until the whole answer is sent, a stream included
            await self._checked(scope, receive, send)
        finally:
            self.active -= 1

    async def _checked(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Read the body up to the limit, then call the application with it."""
        length = _header(scope, b"content-length")
        too_large = length.isdigit() and int(length) > self.max_body
        body = bytearray()
        more = not too_large
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body += message.get("body", b"")
            more = message.get("more_body", False)
            if len(body) > self.max_body:
                too_large, more = True, False
        if too_large:
            text = f"request body is larger than {self.max_body} bytes"
            await self.error(413, text, "invalid_request_error")(scope, receive, send)
            return
        given = False

        async def replay() -> Message:
            nonlocal given
            if given:
                return await receive()  # a streaming answer waits here for a disconnect
            given = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


def _header(scope: Scope, name: bytes) -> bytes:
    """The first header ``name`` (lowercase), empty if there is none."""
    return next((value for key, value in scope["headers"] if key == name), b"")
