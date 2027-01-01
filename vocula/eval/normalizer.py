"""Evaluation normalizer: written text → spoken words for CER references and ASR hypotheses."""

from __future__ import annotations

from functools import cache
from importlib import import_module
from types import ModuleType

BUILTIN_NORMALIZER = "vocula"


@cache
def _normalizer(name: str) -> ModuleType:
    try:
        module = import_module(name)
    except ModuleNotFoundError as err:
        if err.name is None or not name.startswith(err.name):
            raise  # the module exists but lacks a dependency itself
        raise ValueError(
            f"normalizer {name!r}: no such module; use {BUILTIN_NORMALIZER!r} or a path to "
            "a module with normalize() and latin()"
        ) from err
    missing = [f for f in ("normalize", "latin") if not callable(getattr(module, f, None))]
    if missing:
        raise ValueError(f"normalizer {name!r}: missing functions {missing}")
    return module


def check_normalizer(name: str) -> None:
    """``ValueError`` (or ``ImportError``) if normalizer ``name`` does not exist."""
    if name != BUILTIN_NORMALIZER:
        _normalizer(name)


def normalize(text: str, name: str = BUILTIN_NORMALIZER) -> str:
    """Written text → spoken words with normalizer ``name``."""
    if name == BUILTIN_NORMALIZER:
        from ..lang.ru.normalizer import normalize as builtin

        return builtin(text)
    return str(_normalizer(name).normalize(text))


def latin(text: str, name: str = BUILTIN_NORMALIZER) -> str:
    """Latin-script words → Cyrillic with normalizer ``name``."""
    if name == BUILTIN_NORMALIZER:
        from ..lang.ru.normalizer.normalize import latin as builtin

        return builtin(text)
    return str(_normalizer(name).latin(text))
