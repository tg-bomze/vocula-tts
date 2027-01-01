"""Token inventory of Russian phonetics: specials, punctuation, consonants and vowels."""

from __future__ import annotations

from ..base import BOS as BOS
from ..base import EOS as EOS
from ..base import PAD as PAD
from ..base import PUNCTUATION as PUNCTUATION
from ..base import SP as SP
from ..base import SPECIALS as SPECIALS
from ..base import UNK as UNK

# --- consonants -----------------------------------------------------------------------------
# (phoneme, has soft pair, voiceless). Row order sets token order: stops, fricatives,
# sibilants and x, affricates, sonorants. The soft pair comes right after the hard one.
_consonant_rows: tuple[tuple[str, bool, bool], ...] = (
    ("p", True, True), ("b", True, False), ("t", True, True), ("d", True, False),
    ("k", True, True), ("ɡ", True, False),
    ("f", True, True), ("v", True, False), ("s", True, True), ("z", True, False),
    ("ʂ", False, True), ("ʐ", False, False), ("ɕ", False, True), ("x", True, True),
    ("ts", False, True), ("tɕ", False, True),
    ("m", True, False), ("n", True, False), ("l", True, False), ("r", True, False),
    ("j", False, False),
)  # fmt: skip
_palatal = "ʲ"
# voiced partners of voiceless consonants (х, ц, ч, щ have none)
_voicing_pairs: tuple[tuple[str, str], ...] = (
    ("p", "b"), ("t", "d"), ("k", "ɡ"), ("f", "v"), ("s", "z"), ("ʂ", "ʐ"),
)  # fmt: skip
_sonorant_bases = frozenset("mnlrj")


def _consonants() -> tuple[str, ...]:
    out: list[str] = []
    for phone, paired, _ in _consonant_rows:
        out.append(phone)
        if paired:
            out.append(phone + _palatal)
    return tuple(out)


def _voiceless() -> frozenset[str]:
    out: set[str] = set()
    for phone, paired, deaf in _consonant_rows:
        if deaf:
            out.add(phone)
            if paired:
                out.add(phone + _palatal)
    return frozenset(out)


def _voiced_partner() -> dict[str, str]:
    pairs: dict[str, str] = {}
    for deaf, voiced in _voicing_pairs:
        pairs[deaf] = voiced
        if deaf != "ʂ":  # ш/ж are always hard
            pairs[deaf + _palatal] = voiced + _palatal
    return pairs


CONSONANTS: tuple[str, ...] = _consonants()
# full and reduced vowels: ɐ (first pretonic, word-initial), ə (other unstressed)
VOWELS: tuple[str, ...] = ("a", "o", "e", "i", "u", "ɨ", "ɐ", "ə")
PHONES: tuple[str, ...] = CONSONANTS + VOWELS
SYMBOLS: tuple[str, ...] = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID: dict[str, int] = {symbol: index for index, symbol in enumerate(SYMBOLS)}

PHONE_SET: frozenset[str] = frozenset(PHONES)
VOWEL_SET: frozenset[str] = frozenset(VOWELS)
PHONE_IDS: frozenset[int] = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOWEL_IDS: frozenset[int] = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)

# hard → soft and back (paired only; ж ш ц are always hard, ч щ й always soft)
SOFT: dict[str, str] = {phone: phone + _palatal for phone, paired, _ in _consonant_rows if paired}

VOICELESS: frozenset[str] = _voiceless()
VOICED_PARTNER: dict[str, str] = _voiced_partner()
VOICELESS_PARTNER: dict[str, str] = {voiced: deaf for deaf, voiced in VOICED_PARTNER.items()}
OBSTRUENTS: frozenset[str] = VOICELESS | frozenset(VOICELESS_PARTNER)
SONORANTS: frozenset[str] = frozenset(
    phone for phone in CONSONANTS if phone.rstrip(_palatal) in _sonorant_bases
)

if len(SYMBOLS) != 61 or len(set(SYMBOLS)) != len(SYMBOLS):
    raise AssertionError("inventory: there must be 61 distinct symbols")
