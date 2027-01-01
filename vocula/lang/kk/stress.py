"""Kazakh lexical stress: lexicon exceptions + "last syllable" with unstressable affixes."""

from __future__ import annotations

import gzip
import re
from functools import cache, lru_cache

from ..common.assets import locate
from .assets import VOCABULARY
from .letters import LETTERS, VOWEL_SET

# Word-level results repeat across sentences; the inputs are words, so the caches stay small.
WORD_CACHE = 65536

STRESS = "+"

UNSTRESSED_WORDS: frozenset[str] = frozenset("ма ме ба бе па пе ғой ше да де та те шы ші".split())
_C = "бвгғджзклмнңпрстфхһцчшщ"
# (name, pattern on the lower-case word, minimum syllables left before the tail)
UNSTRESSED_TAILS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    # negative past (+ personal ending): бармады, келмедім, айтпадыңыз; the allomorph must
    # fit the preceding sound (табады "finds" is not a negation)
    (
        "negative_past",
        re.compile(
            r"(?:(?<=[аәеыіоөұүуиялрй])м[ае]|(?<=[мнңжз])б[ае]|(?<=[пқктсшфхч])п[ае])"
            r"(?:ды|ді)(?:м|ң|қ|к|ңыз|ңіз|ңдар|ңдер|ңыздар|ңіздер)?$"
        ),
        1,
    ),
    # predicative personal endings after the present/future vowel: барамын, келеміз,
    # барасың. Bare -сыз/-сіз is left out: after a vowel it is mostly the privative
    # (мағынасыз), which is stressed.
    (
        "predicative",
        re.compile(rf"(?:(?<=[{_C}][аеяи])|(?<=й))(?:мын|мін|мыз|міз|сың|сің|сыңдар|сіңдер)$"),
        1,
    ),
    # predicative endings after a noun/adjective: мұғаліммін, бармын, жоқпын, емеспін
    ("predicative_noun", re.compile(r"(?<=м)(?:мын|мін|мыз|міз)$"), 1),
    ("predicative_noun", re.compile(r"(?<=[лрйжз])(?:мын|мін|мыз|міз)$"), 1),
    ("predicative_noun", re.compile(r"(?<=[пқктсш])(?:пын|пін|пыз|піз)$"), 1),
    # similative: бөрідей, айтарлықтай (stem must keep 2 syllables: құдай, Алтай are roots)
    ("similative", re.compile(r"(?:дай|дей|тай|тей)$"), 2),
    # optative 1sg: жазайын, келейін (дайын, ойын are roots)
    ("optative", re.compile(r"(?<=[ае])(?:йын|йін)$"), 2),
    # imperative particle after polite / 3rd-person imperatives: барыңызшы, келсінші
    (
        "imperative_particle",
        re.compile(r"(?:(?<=ңыз)|(?<=ңіз)|(?<=ңдар)|(?<=ңдер)|(?<=сын)|(?<=сін))(?:шы|ші)$"),
        1,
    ),
)
# Bare imperative + шы/ші (the agent suffix -шы/-ші is stressed: әнші, оқушы).
IMPERATIVE_SHY: frozenset[str] = frozenset(
    "айтшы берші қарашы келші тұршы отыршы жазшы алшы қойшы оқышы тыңдашы".split()
)
# Tails that beat the vocabulary (it stresses the ending: «келем+ін»), and the nouns in it that
# only look like such forms (a possessive, the month name).
_CERTAIN_TAILS: frozenset[str] = frozenset(("negative_past", "predicative", "predicative_noun"))
_NOT_PREDICATIVE: frozenset[str] = frozenset(
    "құрамын тұтамын тұтамыз тамыз елтаңбамыз ағамыз мұрамыз шежіреміз".split()
)

_WORD = re.compile(rf"[{LETTERS}A-Za-z0-9+]+(?:-[{LETTERS}A-Za-z0-9+]+)*")
_KK_WORD = re.compile(rf"[{LETTERS}+]+(?:-[{LETTERS}+]+)*")


def nuclei(word: str) -> list[int]:
    """Indices of syllable nuclei in ``word`` (glide у/и excluded)."""
    lower = word.lower()
    out: list[int] = []
    for i, ch in enumerate(lower):
        if ch not in VOWEL_SET:
            continue
        prev = lower[i - 1] if i else ""
        nxt = lower[i + 1] if i + 1 < len(lower) else ""
        if ch in "уи" and prev in VOWEL_SET and prev not in "уи":
            continue  # тау [taw], қолдау; аи
        if ch == "у" and prev == "и":
            continue  # иу: the glide after a vowel
        if ch == "у" and i == 0 and nxt in VOWEL_SET:
            continue  # уақыт [wɑqət]
        out.append(i)
    return out


def _mark(word: str, index: int) -> str:
    return word[:index] + STRESS + word[index:]


def default_stress(word: str) -> str:
    """Rule-based stress of one word (no lexicon); particles stay unstressed."""
    if STRESS in word:
        return word
    lower = word.lower()
    if lower in UNSTRESSED_WORDS:
        return word
    positions = nuclei(word)
    if not positions:
        return word
    found = unstressed_tail(lower)
    cut = found[1] if found is not None else len(lower)
    candidates = [p for p in positions if p < cut] or positions
    return _mark(word, candidates[-1])


def unstressed_tail(word: str) -> tuple[str, int] | None:
    """``(rule name, start index)`` of the unstressable tail of a lower-case word, if any."""
    if word in IMPERATIVE_SHY:
        return "imperative_particle", len(word) - 2
    positions = nuclei(word)
    for name, pattern, minimum in UNSTRESSED_TAILS:
        match = pattern.search(word)
        if match is not None and len([p for p in positions if p < match.start()]) >= minimum:
            return name, match.start()
    return None


def _wrong_entry(word: str, index: int) -> bool:
    """The vocabulary stress is certainly wrong: on a particle, on a glide («қолда+у») or on a
    personal ending («келем+ін»)."""
    if word in UNSTRESSED_WORDS or index not in nuclei(word):
        return True
    tail = unstressed_tail(word)
    return tail is not None and tail[0] in _CERTAIN_TAILS and word not in _NOT_PREDICATIVE


@cache
def lexicon() -> dict[str, str]:
    """Lower-case word -> stressed form (``+`` before the stressed vowel, none = unstressed):
    the silero-stress vocabulary (``word index``, "+" goes before character ``index``), its wrong
    entries (``_wrong_entry``) replaced by the rule."""
    out: dict[str, str] = {}
    for line in gzip.decompress(locate(VOCABULARY).read_bytes()).decode("utf-8").splitlines():
        if not line.strip():
            continue
        word, index = line.strip().rsplit(maxsplit=1)
        at = int(index)
        out[word] = default_stress(word) if _wrong_entry(word, at) else _mark(word, at)
    return out


def _part(word: str) -> str:
    if not word or STRESS in word:
        return word
    entry = lexicon().get(word.lower())
    if entry is None:
        return default_stress(word)
    if STRESS not in entry:
        return word
    return _mark(word, entry.index(STRESS))


@lru_cache(maxsize=WORD_CACHE)
def stress_word(word: str) -> str:
    """Put ``+`` before the stressed vowel of a Kazakh word (each hyphen part separately)."""
    return "-".join(_part(part) for part in word.split("-"))


def accentuate(text: str) -> str:
    """Stress every Cyrillic word of ``text``; words with Latin letters or digits are skipped."""

    def fix(match: re.Match[str]) -> str:
        token = match[0]
        if not _KK_WORD.fullmatch(token):
            return token
        return stress_word(token)

    return _WORD.sub(fix, text)
