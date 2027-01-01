"""Vocula: a tiny text-to-speech model you can train on any language."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

if TYPE_CHECKING:
    from .api import Vocula


def __getattr__(name: str) -> Any:
    if name == "Vocula":
        from .api import Vocula

        return Vocula
    raise AttributeError(f"module 'vocula' has no attribute {name!r}")


__all__ = ["Vocula", "__version__"]
