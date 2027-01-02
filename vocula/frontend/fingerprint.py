"""Frontend version fingerprints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from ..lang.base import Phonology

_TEXT_SUFFIXES: frozenset[str] = frozenset((".py", ".txt", ".tsv"))
# The debug dump, this module and sample sentences do not affect encoding.
_SKIP: frozenset[str] = frozenset(
    ("frontend/__main__.py", "frontend/fingerprint.py", "frontend/samples.py")
)
_SKIP_IN_PACKS: frozenset[str] = frozenset(("README.md", "samples.py"))
# Hash salt: the project's former name. Not a label to rename: any other value makes every
# existing checkpoint, export and prepared dataset unreadable.
_VERSION = "tsss-frontend-v3"

# Previous fingerprint → current one when the token meaning is the same.
# 56a059a9…: ru+kk before the inventory was built from language phonologies
# (vocula/lang/<code>/phonology.py).
COMPATIBLE: dict[str, str] = {
    "56a059a942bd22e08e07482c3ac80d84d852548cbfa2c1dcd8e6858ada210ba6": (
        "91379e833c1eda50e3bf19f2e3ecabadaed91146c09a3ad2e0507a84edfd437d"
    ),
}
# Earlier full hashes whose code reads text without "+" the same way, except the names of
# companies and products (they used to be in a table, now they belong in the user dictionary) and
# of digits, signs, links and acronyms (more of them are read now; words are read as before),
# and of Kazakh letters in a text read as Russian (they used to be an error).
# Empty the set when the reading of ordinary text changes.
COMPATIBLE_FULL: frozenset[str] = frozenset(
    (
        "83d83c691043b03b5089c00821ded0758b81a3eaa0510ff174b05e681f4d4abc",
        "e43bcac97787f6b8cd5b3095a3bdafa73a02bed3f0bba3de36f3dd9db826ea17",
        "ccb216324b1260fc3b4ff69f89aa97b3c2acd9fcdc24ea7aef636f7c8a2b8ade",
        "b924263fd4203005d84dc13f7621f5a0a023d20dc64cb07bb54ab26f9ae3e7f8",
    )
)
# Metadata without ``languages`` were written when the inventory had two languages (ru, kk).
LEGACY_LANGUAGES: int = 2
# Probe modes: (stress_mode, fold_yo).
_PROBE_MODES: tuple[tuple[str, bool], ...] = (("dict", False), ("none", False), ("dict", True))


def digest(files: Iterable[tuple[str, bytes]]) -> str:
    """sha256 over (relative path, bytes) pairs; input order does not matter."""
    sha = hashlib.sha256()
    for name, data in sorted(files):
        # length before content, so file boundaries cannot shift
        sha.update(f"{name}\0{len(data)}\0".encode())
        sha.update(data)
    return sha.hexdigest()


def _sources(root: Path, codes: Sequence[str]) -> list[Path]:
    """Frontend files for languages ``codes``: shared code, top-level ``lang`` modules, these
    languages' packs and the shared ``lang`` packages (without ``phonology.py``) they import.
    Other languages' packs are excluded: a new language does not change the fingerprint of
    earlier models."""

    def files(package: Path) -> list[Path]:
        return sorted(
            path
            for path in package.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix != ".pyc"
            and path.name not in _SKIP_IN_PACKS
            and not path.name.startswith(".")  # .DS_Store and the like differ by machine
        )

    paths = [root / "symbols.py"]
    paths += (root / "frontend").glob("*.py")
    paths += (root / "lang").glob("*.py")
    own = [path for code in codes for path in files(root / "lang" / code)]
    shared = sorted(
        package
        for package in (root / "lang").iterdir()
        if package.is_dir()
        and package.name != "__pycache__"
        and not (package / "phonology.py").exists()
    )
    text = "\n".join(path.read_text(encoding="utf-8") for path in own if path.suffix == ".py")
    for package in shared:
        if f"..{package.name}" in text:
            paths += files(package)
    paths += own
    return paths


def _read(path: Path) -> bytes:
    data = path.read_bytes()
    # git on Windows may rewrite line endings; the fingerprint must not depend on that
    return data.replace(b"\r\n", b"\n") if path.suffix in _TEXT_SUFFIXES else data


def fingerprint_full(languages: int | Sequence[str] | None = None) -> str:
    """Hash of the frontend files for the first inventory languages (``None`` — the default
    set): 64 hex characters, identical on any machine."""
    return _fingerprint_full(_key(languages))


@cache
def _fingerprint_full(count: int) -> str:
    from ..symbols import LANGUAGES

    root = Path(__file__).resolve().parents[1]
    files = [
        (path.relative_to(root).as_posix(), path) for path in _sources(root, LANGUAGES[:count])
    ]
    return digest((name, _read(path)) for name, path in files if name not in _SKIP)


# Phonology fields that define token meaning.
_PHONOLOGY_CONTRACT: tuple[str, ...] = (
    "code",
    "index",
    "phones",
    "fillers",
    "letters",
    "vowel_letters",
    "new_features",
    "max_onset",
)


def _plain(value: Any) -> Any:
    """A constant's value in a form JSON serializes unambiguously."""
    if isinstance(value, Mapping):
        return [[_plain(k), _plain(v)] for k, v in sorted(value.items(), key=lambda kv: kv[0])]
    if isinstance(value, (frozenset, set)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Phonology):  # aligner labels and growth donors do not define tokens
        return _plain({name: getattr(value, name) for name in _PHONOLOGY_CONTRACT})
    raise TypeError(f"frontend constant of unexpected type: {type(value).__name__}")


# Constants that do not define token meaning: the default model language set picks a prefix
# of the tables, and the tables themselves are part of the contract.
_NOT_CONTRACT: frozenset[str] = frozenset({"DEFAULT_LANGUAGE_COUNT"})


def _constants(module: ModuleType, prefix: str = "") -> dict[str, Any]:
    names = sorted(
        name
        for name, value in vars(module).items()
        if name.isupper()
        and name.startswith(prefix)
        and name not in _NOT_CONTRACT
        and not isinstance(value, ModuleType)
    )
    return {name: _plain(getattr(module, name)) for name in names if not name.startswith("_")}


def _sha(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def contract(languages: int | tuple[str, ...] | None = None) -> str:
    """Hash of what defines index meaning for the first inventory languages (``None`` — the
    default set): symbols, letters, features, source codes. Languages appended later do not
    change it."""
    from .. import symbols, types
    from .features import ART_FEATURES, articulatory_table

    tables = symbols.language_tables(languages)
    size = symbols.inventory(languages)
    constants = _constants(symbols)
    constants.update({name: _plain(value) for name, value in tables.items()})
    table = np.ascontiguousarray(
        articulatory_table()[: size.vocab_size, : size.n_art], dtype=np.float32
    )
    return _sha(
        {
            "symbols": constants,
            "art_features": list(ART_FEATURES[: size.n_art]),
            "art_table": hashlib.sha256(table.tobytes()).hexdigest(),
            "art_shape": list(table.shape),
            "src": _constants(types, "SRC_"),
        }
    )


def probe_phrases(languages: int | Sequence[str] | None = None) -> list[tuple[str, str]]:
    """``Language.probe`` phrases of the first inventory languages (``None`` — the default set):
    pairs (phrase, ``language`` to encode it with)."""
    from ..symbols import LANGUAGES
    from .languages import get

    specs = [get(code) for code in LANGUAGES[: _key(languages)]]
    return [
        (text, "auto" if spec.core or spec.segment is not None else spec.code)
        for spec in specs
        for text in spec.probe
    ]


@cache
def probe(languages: int | tuple[str, ...] | None = None) -> str:
    """Hash of model inputs from ``encode(stressed=True)`` on ``probe_phrases``."""
    from .encode import encode

    out: list[Any] = []
    phrases = probe_phrases(languages)
    for mode, fold_yo in _PROBE_MODES:
        for text, language in phrases:
            utt = encode(text, stressed=True, stress_mode=mode, fold_yo=fold_yo, language=language)
            fields = {
                field.name: getattr(utt, field.name).tolist()
                for field in dataclasses.fields(utt)
                if isinstance(getattr(utt, field.name), np.ndarray)
            }
            fields["sent_type"] = int(utt.sent_type)
            fields["symbols"] = list(utt.symbols)
            out.append(fields)
    return _sha(out)


def _key(languages: int | Sequence[str] | None) -> int:
    from ..symbols import language_count

    return language_count(
        languages if isinstance(languages, int) or languages is None else tuple(languages)
    )


@cache
def _fingerprint(count: int) -> str:
    return _sha({"version": _VERSION, "contract": contract(count), "probe": probe(count)})


def fingerprint(languages: int | Sequence[str] | None = None) -> str:
    """Token contract fingerprint (strict check) for the first inventory languages
    (``languages``: codes or their count; ``None`` — the default set): 64 hex characters."""
    return _fingerprint(_key(languages))


def languages_of(meta: Mapping[str, Any]) -> tuple[str, ...]:
    """Languages the metadata were written with: ``meta["languages"]``, or, for metadata
    predating language sets, the first ``LEGACY_LANGUAGES`` inventory languages."""
    from ..symbols import LANGUAGES

    saved = meta.get("languages")
    return tuple(saved) if saved else LANGUAGES[:LEGACY_LANGUAGES]


def same(saved: Any, languages: int | Sequence[str] | None = None) -> bool:
    """The saved fingerprint matches the current contract for these languages (honouring
    ``COMPATIBLE``)."""
    current = fingerprint(languages)
    return saved == current or COMPATIBLE.get(str(saved)) == current


def same_full(saved: Any, languages: int | Sequence[str] | None = None) -> bool:
    """The saved full hash is current or reads ordinary text the same way
    (``COMPATIBLE_FULL``)."""
    return saved in COMPATIBLE_FULL or saved == fingerprint_full(languages)


def stamp(languages: int | Sequence[str] | None = None) -> dict[str, Any]:
    """Fingerprint fields for checkpoint, export or prepared-data metadata."""
    from ..symbols import LANGUAGES

    count = _key(languages)
    return {
        "frontend": fingerprint(count),
        "frontend_full": fingerprint_full(count),
        "languages": list(LANGUAGES[:count]),
    }


def check(
    meta: Mapping[str, Any],
    where: str,
    *,
    allow_mismatch: bool = False,
    hint: str = "",
    stacklevel: int = 2,
) -> bool:
    """Check the fingerprints in ``meta`` against the current frontend; ``True`` — contract match.

    A token contract mismatch (``meta["frontend"]``) raises ``ValueError`` with ``hint``
    appended (how to allow loading), or warns with ``allow_mismatch=True``. A full-hash mismatch
    (``meta["frontend_full"]``, if recorded) is always just a warning.
    """
    languages = languages_of(meta)
    saved, current = meta.get("frontend"), fingerprint(languages)
    if not same(saved, languages):
        message = (
            f"{where}: frontend fingerprint {str(saved)[:12]}… does not match the current "
            f"{current[:12]}…: tokens of marked text mean something else"
        )
        if not allow_mismatch:
            raise ValueError(message + (f" ({hint})" if hint else ""))
        warnings.warn(message, stacklevel=stacklevel + 1)
        return False
    full = meta.get("frontend_full")
    if full is not None and not same_full(full, languages):
        warnings.warn(
            f"{where}: frontend code changed ({str(full)[:12]}… → "
            f"{fingerprint_full(languages)[:12]}…), "
            'tokens of marked text are the same; reading of text without "+" may have changed',
            stacklevel=stacklevel + 1,
        )
    return True
