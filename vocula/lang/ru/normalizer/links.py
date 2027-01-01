"""Web links and e-mail addresses read as they are dictated."""

from __future__ import annotations

import re

_LINK = re.compile(r"(?<![\w@])(?:https?://|www\.)[^\s<>\"()«»]+", re.IGNORECASE)
_EMAIL = re.compile(r"(?<![\w.@-])[A-Za-z0-9_][\w.-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_SCHEME = re.compile(r"^https?://", re.IGNORECASE)
_AFTER_PATH = re.compile(r"[?#].*$")  # query and anchor: nobody dictates them
_SENTENCE_MARKS = ".,!?;:…"
_SAID: dict[str, str] = {
    ".": " точка ",
    "/": " слэш ",
    "@": " собака ",
    "-": " дефис ",
    "_": " нижнее подчёркивание ",
}


def _dictate(written: str) -> str:
    return "".join(_SAID.get(char, char) for char in written).strip()


def _link(match: re.Match[str]) -> str:
    written = match[0].rstrip(_SENTENCE_MARKS)
    marks = match[0][len(written) :]
    address = _AFTER_PATH.sub("", _SCHEME.sub("", written)).strip("/")
    return _dictate(address) + marks


def links(text: str) -> str:
    """``https://example.com/news`` → «example точка com слэш news»; the words are read later."""
    text = _LINK.sub(_link, text)
    return _EMAIL.sub(lambda match: _dictate(match[0]), text)
