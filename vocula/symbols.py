"""Vocula symbol tables: model tokens, accentor symbols, punctuation classes, languages."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from . import lang as _lang
from .lang.base import BOS, EOS, PAD, PUNCTUATION, SP, SPECIALS, UNK, Phonology


def _phonologies() -> tuple[Phonology, ...]:
    """Phonologies of all ``vocula.lang`` packages in ``index`` order (0, 1, 2… with no gaps)."""
    found: list[Phonology] = []
    for info in pkgutil.iter_modules(_lang.__path__):
        if not info.ispkg:
            continue
        name = f"{_lang.__name__}.{info.name}.phonology"
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as err:
            if err.name == name:
                continue  # a package without its own phonology: a language using others' phonemes
            raise
        if module.PHONOLOGY.code != info.name:
            raise AssertionError(f"{name}: phonology code {module.PHONOLOGY.code!r} ≠ package")
        found.append(module.PHONOLOGY)
    found.sort(key=lambda item: item.index)
    if [item.index for item in found] != list(range(len(found))):
        raise AssertionError(f"phonology indices: {[(i.code, i.index) for i in found]}")
    seen: set[str] = set(SPECIALS) | set(PUNCTUATION)
    for item in found:
        repeated = seen & {*item.phones, *item.fillers}
        if repeated:
            raise AssertionError(
                f"{item.code}: symbols {sorted(repeated)} are already in the inventory"
            )
        seen |= {*item.phones, *item.fillers}
    letters: set[str] = set()
    for item in found:
        repeated = letters & set(item.letters)
        if repeated or len(set(item.letters)) != len(item.letters):
            raise AssertionError(
                f"{item.code}: letters {sorted(repeated)} already belong to earlier languages"
            )
        letters |= set(item.letters)
    return tuple(found)


PHONOLOGIES: tuple[Phonology, ...] = _phonologies()
# Accentor letters outside languages: punctuation marks (placed after the first language's letters).
CHAR_PAD, CHAR_BOS, CHAR_EOS, CHAR_UNK = "<pad>", "<bos>", "<eos>", "<unk>"
CHAR_OTHER: tuple[str, ...] = (" ", "-", ",", ".", "?", "!", ";", ":", '"', "(", ")", "—", "…")
# Number of articulatory features shared by all languages (table in vocula.frontend.features).
N_BASE_ART: int = 24


def _tables(items: tuple[Phonology, ...]) -> dict[str, Any]:
    """Tables that depend on the language set: module constant values for the languages
    ``items`` (the first ones by ``index``). Key names are the constant names below."""
    phones = tuple(phone for item in items for phone in item.phones)
    vowels = tuple(phone for item in items for phone in item.vowels)
    fillers = tuple(tag for item in items for tag in item.fillers)
    symbols = (
        SPECIALS
        + PUNCTUATION
        + tuple(symbol for item in items for symbol in (*item.phones, *item.fillers))
    )
    to_id = {s: i for i, s in enumerate(symbols)}
    chars = (
        CHAR_PAD,
        CHAR_BOS,
        CHAR_EOS,
        CHAR_UNK,
        *(items[0].letters if items else ""),
        *CHAR_OTHER,
        *(char for item in items[1:] for char in item.letters),
    )
    return {
        "PHONOLOGIES": items,
        "LANGUAGES": tuple(item.code for item in items),
        "LANGUAGE_IDS": {item.code: item.index for item in items},
        "PHONES": phones,
        "VOWELS": vowels,
        "CONSONANTS": tuple(phone for item in items for phone in item.consonants),
        "PHONE_SET": frozenset(phones),
        "VOWEL_SET": frozenset(vowels),
        "VOICELESS": frozenset(
            phone
            for item in items
            for phone in item.consonants
            if "voiced" not in item.phones[phone].split()
        ),
        "SONORANTS": frozenset(
            phone
            for item in items
            for phone in item.consonants
            if "sonorant" in item.phones[phone].split()
        ),
        "PHONE_LANGUAGE": {phone: item.index for item in items for phone in item.phones},
        "FILLERS": fillers,
        "SYMBOLS": symbols,
        "SYMBOL_TO_ID": to_id,
        "VOCAB_SIZE": len(symbols),
        "SPEECH_IDS": frozenset(
            [to_id[p] for p in phones] + [to_id[UNK]] + [to_id[f] for f in fillers]
        ),
        "VOWEL_IDS": frozenset(to_id[v] for v in vowels),
        "CHAR_LETTERS": "".join(item.letters for item in items),
        "CHARS": chars,
        "CHAR_TO_ID": {c: i for i, c in enumerate(chars)},
        "N_CHARS": len(chars),
        "N_ART": N_BASE_ART + sum(len(item.new_features) for item in items),
    }


# Default model language set: the first two languages of the inventory (Russian and Kazakh).
# ``None`` in the language-set functions means this; the whole inventory is ``len(PHONOLOGIES)``.
DEFAULT_LANGUAGE_COUNT: int = 2


def language_count(languages: int | Sequence[str] | None = None) -> int:
    """How many leading inventory languages are in the set ``languages`` (``None`` — the default
    set, ``DEFAULT_LANGUAGE_COUNT``).

    A model's language set is always the first languages by ``index``: model tables are a
    prefix of the shared tables, symbol ids are shared. Codes out of order or with a gap raise
    ``ValueError``.
    """
    if languages is None:
        return min(DEFAULT_LANGUAGE_COUNT, len(PHONOLOGIES))
    if isinstance(languages, int):
        count = languages
    else:
        codes = tuple(languages)
        count = len(codes)
        if codes != LANGUAGES[:count]:
            raise ValueError(
                f"model languages {codes}: must be the first inventory languages in order, "
                f"{LANGUAGES}"
            )
    if not 1 <= count <= len(PHONOLOGIES):
        raise ValueError(f"{count} languages: the inventory has {len(PHONOLOGIES)}")
    return count


@cache
def language_tables(languages: int | tuple[str, ...] | None = None) -> dict[str, Any]:
    """Tables for the first inventory languages (``language_count``): same as the module
    constants, but without languages the model does not know."""
    return _tables(PHONOLOGIES[: language_count(languages)])


@dataclass(frozen=True)
class Inventory:
    """Vocabulary sizes of a model that knows the first ``len(languages)`` languages."""

    languages: tuple[str, ...]
    vocab_size: int
    n_chars: int
    n_art: int


@cache
def inventory(languages: int | tuple[str, ...] | None = None) -> Inventory:
    """Vocabulary sizes for a language set (``None`` — the default set, ru+kk)."""
    tables = language_tables(languages)
    return Inventory(tables["LANGUAGES"], tables["VOCAB_SIZE"], tables["N_CHARS"], tables["N_ART"])


_ALL = _tables(PHONOLOGIES)

# --- Languages -------------------------------------------------------------------------------
# A language id is its ``index``. The frontend determines each word's language
# (``frontend.language``); the model input has no language label. The model knows the first
# inventory languages (``ModelConfig.languages``).
LANGUAGES: tuple[str, ...] = _ALL["LANGUAGES"]
LANGUAGE_IDS: dict[str, int] = _ALL["LANGUAGE_IDS"]

PHONES: tuple[str, ...] = _ALL["PHONES"]
VOWELS: tuple[str, ...] = _ALL["VOWELS"]
CONSONANTS: tuple[str, ...] = _ALL["CONSONANTS"]
PHONE_SET: frozenset[str] = _ALL["PHONE_SET"]
VOWEL_SET: frozenset[str] = _ALL["VOWEL_SET"]
# For syllabification: voiceless (no "voiced" feature) and sonorant consonants of all languages.
VOICELESS: frozenset[str] = _ALL["VOICELESS"]
SONORANTS: frozenset[str] = _ALL["SONORANTS"]
# The language that introduced the phoneme (for a shared one, the first language having it).
PHONE_LANGUAGE: dict[str, int] = _ALL["PHONE_LANGUAGE"]

# --- Model tokens ----------------------------------------------------------------------------
# Special symbols and punctuation, then per language: phonemes and fillers.
FILLERS: tuple[str, ...] = _ALL["FILLERS"]
SYMBOLS: tuple[str, ...] = _ALL["SYMBOLS"]
SYMBOL_TO_ID: dict[str, int] = _ALL["SYMBOL_TO_ID"]
VOCAB_SIZE: int = _ALL["VOCAB_SIZE"]

PAD_ID: int = SYMBOL_TO_ID[PAD]
BOS_ID: int = SYMBOL_TO_ID[BOS]
EOS_ID: int = SYMBOL_TO_ID[EOS]
SP_ID: int = SYMBOL_TO_ID[SP]
UNK_ID: int = SYMBOL_TO_ID[UNK]

# "Voiced" (sounding) tokens: phonemes, <unk> and fillers. Each lasts >= 1 frame.
SPEECH_IDS: frozenset[int] = _ALL["SPEECH_IDS"]
VOWEL_IDS: frozenset[int] = _ALL["VOWEL_IDS"]
# Pause-carrying tokens: special symbols (except <pad>, <unk>) and punctuation. Duration >= 0.
PAUSABLE_IDS: frozenset[int] = frozenset(
    [BOS_ID, EOS_ID, SP_ID] + [SYMBOL_TO_ID[p] for p in PUNCTUATION]
)

# --- Accentor symbols (letter level) ---------------------------------------------------------
# Letters of all languages. The first language's letters precede the punctuation marks, the others
# follow them (in language order), so ids of existing symbols do not shift. The accentor chooses
# stress only for words of the core language; letters of other languages are context.
CHAR_LETTERS: str = _ALL["CHAR_LETTERS"]
CHARS: tuple[str, ...] = _ALL["CHARS"]
CHAR_TO_ID: dict[str, int] = _ALL["CHAR_TO_ID"]
N_CHARS: int = _ALL["N_CHARS"]

# --- Punctuation classes for per-phoneme streams (baseline: "punctuation on every phoneme") ---
# 0 — "no mark" (utterance start/end without a mark). Original marks, before tokenizer merging.
PUNCT_CLASSES: tuple[str, ...] = ("<none>", ",", ".", "?", "!", ";", ":", "—", "…", "(", ")", '"')
PUNCT_TO_CLASS: dict[str, int] = {p: i for i, p in enumerate(PUNCT_CLASSES)}
N_PUNCT: int = len(PUNCT_CLASSES)

# Utterance type: 0 statement, 1 question with a wh-word, 2 yes/no question (without one),
# 3 exclamation, 4 trailing off (…).
SENT_TYPES: tuple[str, ...] = ("statement", "wh_question", "yn_question", "exclamation", "trailing")
N_SENT_TYPES: int = len(SENT_TYPES)

# Phoneme position in the word: 0 — not a phoneme, 1 start, 2 middle, 3 end, 4 one-phoneme word.
N_WORD_POS: int = 5

# Pause classes (``model.pause_classes``): 0 unknown, 1 no pause, 2 short, 3 medium, 4 long.
# From audio (training) — 1..4; from text (synthesis) only the long pause at "…" is known,
# everything else is 0. "Unknown" and "no pause" are different classes: otherwise at synthesis
# the model would hear "no pause" everywhere.
N_PAUSE_CLASSES: int = 5
PAUSE_LONG: int = 4

# Number of articulatory features per symbol (table in vocula.frontend.features): shared
# columns plus those appended by languages.
N_ART: int = _ALL["N_ART"]
