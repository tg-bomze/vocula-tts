"""Registry of frontend languages."""

from __future__ import annotations

import importlib
import os
import pkgutil
import threading
from collections.abc import Sequence

from .. import lang as _lang
from ..lang.base import Language
from ..symbols import LANGUAGE_IDS, SYMBOL_TO_ID

ENTRY_POINT_GROUP = "vocula.languages"
DICTIONARIES_ENV = "VOCULA_DICTIONARIES"
AUTO_DICTIONARIES_ENV = "VOCULA_AUTO_DICTIONARIES"

_REGISTRY: dict[str, Language] = {}
_IDS: dict[str, int] = {}
_loaded = False  # set after the registry is complete: other threads must not see a partial one
_loading = False
_load_lock = threading.RLock()
_with_dictionary: set[str] = set()  # languages whose dictionary is already loaded
_dictionary_lock = threading.Lock()


def register(language: Language, *, replace: bool = False) -> int:
    """Add a language to the registry; return its id (``Utterance.lang``). A language with its
    own phonology keeps its id from ``vocula.symbols.LANGUAGE_IDS``; others get the next ones."""
    if language.core and any(
        other.core and other.code != language.code for other in _REGISTRY.values()
    ):
        raise ValueError(
            "the frontend has a single core language; a new language must be rule-based"
        )
    if language.code in _REGISTRY and not replace:
        raise ValueError(f"language {language.code!r} is already registered")
    missing = [phone for phone in language.own_phones if phone not in SYMBOL_TO_ID]
    if missing:
        raise ValueError(
            f"{language.code}: phonemes {missing} are not in the vocula.symbols.SYMBOLS inventory; "
            "new phonemes are added by the language's phonology (vocula/lang/<code>/phonology.py)"
        )
    _REGISTRY[language.code] = language
    if language.code not in _IDS:
        taken = set(_IDS.values()) | set(LANGUAGE_IDS.values())
        _IDS[language.code] = LANGUAGE_IDS.get(language.code, max(taken, default=-1) + 1)
    return _IDS[language.code]


def unregister(code: str) -> None:
    """Remove a plugged-in language from the registry (language pack tests); not built-ins."""
    if code in LANGUAGE_IDS:
        raise ValueError(f"built-in language {code!r} cannot be removed")
    _REGISTRY.pop(code, None)
    _IDS.pop(code, None)


def _builtin() -> None:
    """Languages of ``vocula.lang`` packs: those with a phonology first (by id), then the rest."""
    found: list[Language] = []
    for info in pkgutil.iter_modules(_lang.__path__):
        if not info.ispkg:
            continue
        name = f"{_lang.__name__}.{info.name}.language"
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as err:
            if err.name == name:
                continue
            raise
        found.append(module.LANGUAGE)
    found.sort(key=lambda item: (LANGUAGE_IDS.get(item.code, len(LANGUAGE_IDS)), item.code))
    for language in found:
        if language.code not in _REGISTRY:
            register(language)


def load_plugins() -> list[str]:
    """Register languages from ``vocula.languages`` entry points; return their codes."""
    from importlib.metadata import entry_points

    added: list[str] = []
    for point in entry_points(group=ENTRY_POINT_GROUP):
        language = point.load()
        if not isinstance(language, Language):
            raise TypeError(f"entry point {point.name!r}: expected a Language, not {language!r}")
        if language.code not in _REGISTRY:
            register(language)
            added.append(language.code)
    return added


def use_dictionary(code: str, path: str) -> int:
    """Load the pronunciation dictionary of language ``code`` from a file; return the word count."""
    language = get(code)
    if language.dictionary is None:
        raise ValueError(f"language {code!r} has no pluggable dictionary")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"dictionary {code}: no file {path}")
    count = language.dictionary(path)
    _with_dictionary.add(code)
    return count


def auto_dictionaries() -> bool:
    """Dictionaries from the data repository load by themselves (``VOCULA_AUTO_DICTIONARIES``
    is not 0)."""
    value = os.environ.get(AUTO_DICTIONARIES_ENV, "").strip().lower()
    return value not in ("0", "false", "no", "off")


def ensure_dictionary(code: str) -> None:
    """Load the dictionary of language ``code`` from the data repository unless a dictionary is
    already loaded (``use_dictionary``, ``VOCULA_DICTIONARIES``) or automatic loading is off.
    Called by ``encode`` for every language piece; the first call downloads the file if needed
    (``vocula.lang.common.assets``) and may take seconds for a large dictionary."""
    if code in _with_dictionary or not auto_dictionaries():
        return
    language = get(code)
    if language.dictionary is None or language.dictionary_asset is None:
        return
    from ..lang.common.assets import AssetError, locate

    with _dictionary_lock:
        if code not in _with_dictionary:
            try:
                path = locate(language.dictionary_asset)
            except AssetError as error:
                raise AssetError(
                    f"{error}. To go without the dictionary ({code}): {AUTO_DICTIONARIES_ENV}=0"
                    " (stress and reading of unknown words are then approximate, and the tokens"
                    " differ)"
                ) from error
            language.dictionary(str(path))
            _with_dictionary.add(code)


def load_dictionaries(spec: str | None = None) -> dict[str, int]:
    """Dictionaries from ``spec`` (default: the ``VOCULA_DICTIONARIES`` variable), comma-separated
    ``code=path``; return {code: word count}."""
    spec = os.environ.get(DICTIONARIES_ENV, "") if spec is None else spec
    loaded: dict[str, int] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        code, sep, path = item.partition("=")
        if not sep:
            raise ValueError(f"{DICTIONARIES_ENV}: expected 'code=path', not {item!r}")
        loaded[code.strip()] = use_dictionary(code.strip(), os.path.expanduser(path.strip()))
    return loaded


def _ensure() -> None:
    """Fill the registry on first access. Concurrent callers wait for the first one; calls made
    while loading (``use_dictionary`` → ``get``) come from the same thread and pass through."""
    global _loaded, _loading
    if _loaded:
        return
    with _load_lock:
        if _loaded or _loading:
            return
        _loading = True
        try:
            _builtin()
            load_plugins()
            load_dictionaries()
            _loaded = True
        finally:
            _loading = False


def get(code: str) -> Language:
    """Language by code; an unknown code raises ``ValueError`` listing the available ones."""
    _ensure()
    if code not in _REGISTRY:
        raise ValueError(f"language {code!r}; available {codes()}")
    return _REGISTRY[code]


def codes() -> tuple[str, ...]:
    """Codes of all registered languages: built-in first, then plugged-in."""
    _ensure()
    return tuple(_REGISTRY)


def language_id(code: str) -> int:
    """Language id in ``Utterance.lang``."""
    get(code)
    return _IDS[code]


def core() -> Language:
    """The core language."""
    _ensure()
    return next(language for language in _REGISTRY.values() if language.core)


def by_id(index: int) -> Language:
    """Language by its ``Utterance.lang`` id."""
    _ensure()
    for code, value in _IDS.items():
        if value == index:
            return _REGISTRY[code]
    raise ValueError(f"no language with id {index}")


def inline_language(phones: Sequence[str], spelling: str) -> int | None:
    """Language of ``word{phonemes}`` from distinctive phonemes and letters; ``None`` if unclear."""
    _ensure()
    lower = spelling.lower()
    for code, language in _REGISTRY.items():
        if language.core:
            continue
        own = set(language.own_phones)
        if any(phone in own for phone in phones) or any(c in language.own_letters for c in lower):
            return _IDS[code]
    return None
