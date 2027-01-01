"""Turkish: letters → phonemes and stress."""

from __future__ import annotations

import re

from ..common.rules import Phones, emit, mark, units

VOWEL_LETTERS = "aeıioöuüâîû"
_FRONT = frozenset("eiöüâî")
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɨ", "ɵ", "ʏ"})
_PALATAL = {"k": "kʲ", "g": "ɡʲ", "l": "lʲ"}
_SIMPLE: dict[str, tuple[str, ...]] = {
    "a": ("a",),
    "e": ("e",),
    "ı": ("ɨ",),
    "i": ("i",),
    "o": ("o",),
    "ö": ("ɵ",),
    "u": ("u",),
    "ü": ("ʏ",),
    "â": ("a",),
    "î": ("i",),
    "û": ("u",),
    "b": ("b",),
    "c": ("dʒ",),
    "ç": ("tʃ",),
    "d": ("d",),
    "f": ("f",),
    "g": ("ɡ",),
    "h": ("h",),
    "j": ("ʐ",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "q": ("k",),
    "r": ("ɾ",),
    "s": ("s",),
    "ş": ("ʂ",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "y": ("j",),
    "z": ("z",),
}
UNSTRESSED: frozenset[str] = frozenset(
    ("mi", "mı", "mu", "mü", "de", "da", "ki", "ile", "ve", "ya", "ise", "bile", "dahi", "ne")
    + ("mıyım", "miyim", "muyum", "müyüm", "mısın", "misin", "musun", "müsün")
    + ("mıyız", "miyiz", "muyuz", "müyüz", "mısınız", "misiniz", "musunuz", "müsünüz")
)
# Present tense: the vowel before -yor is stressed (gel+iyorum), in the negative the one before
# -mi- (g+elmiyorum).
_PRESENT = re.compile(
    r"(?P<vowel>[ıiuü])yor(?:um|sun|uz|sunuz|lar|du|dum|dun|duk|dunuz|lardı|muş)?$"
)
# Stems in m whose present tense is not a negative form: gömüyor, emiyor.
_M_STEMS = frozenset(("göm", "em", "yum", "um"))
# Word → index of the stressed syllable from the start (zero-based).
EXCEPTIONS: dict[str, int] = {
    "şimdi": 0,
    "nasıl": 0,
    "nerede": 0,
    "nereye": 0,
    "nereden": 0,
    "neden": 0,
    "niçin": 0,
    "evet": 0,
    "hayır": 0,
    "yarın": 0,
    "sonra": 0,
    "önce": 0,
    "belki": 0,
    "çünkü": 0,
    "ama": 0,
    "fakat": 0,
    "lütfen": 0,
    "merhaba": 0,
    "tamam": 1,
    "bugün": 0,
    "yalnız": 0,
    "hepsi": 0,
    "ankara": 0,
    "istanbul": 1,
    "türkiye": 0,
    "avrupa": 1,
    "amerika": 1,
    "izmir": 0,
    "londra": 0,
    "lokanta": 1,
    "hiç": 0,
    "yine": 0,
    "daima": 0,
    "asla": 0,
    "aslında": 0,
}


def lower(text: str) -> str:
    """Turkish lowercase: I → ı, İ → i."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def stress(word: str) -> str:
    """Word with «+»: the last syllable or the one from ``EXCEPTIONS`` (particles: no «+»)."""
    if word in UNSTRESSED:
        return word
    vowels = [i for i, char in enumerate(word) if char in VOWEL_LETTERS]
    if not vowels:
        return word
    present = _PRESENT.search(word) if word not in EXCEPTIONS else None
    if present is not None:
        stem = [i for i in vowels if i < present.start()]
        before = word[: present.start()]
        negative = bool(stem) and before.endswith("m") and before not in _M_STEMS
        return mark(word, stem[-1] if negative else present.start())
    syllable = EXCEPTIONS.get(word, len(vowels) - 1)
    return mark(word, vowels[min(syllable, len(vowels) - 1)])


def _front(letters: list[str], index: int) -> bool:
    if index + 1 < len(letters) and letters[index + 1] in VOWEL_LETTERS:
        return letters[index + 1] in _FRONT
    before = next((c for c in reversed(letters[:index]) if c in VOWEL_LETTERS), None)
    if before is not None:
        return before in _FRONT
    after = next((c for c in letters[index + 1 :] if c in VOWEL_LETTERS), "")
    return after in _FRONT


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading)
    letters = [piece for piece, _ in parts]
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        if piece == "ğ":
            after = letters[i + 1] if i + 1 < len(letters) else ""
            if out and out[-1][0] in _VOWELS and (not after or after not in VOWEL_LETTERS):
                out.append(out[-1])  # long vowel
            continue
        sound = _SIMPLE.get(piece, ())
        if piece in _PALATAL and _front(letters, i):
            sound = (_PALATAL[piece],)
        emit(out, sound, stressed, _VOWELS)
    return out
