"""English pronunciation dictionary in ARPAbet format."""

from __future__ import annotations

from pathlib import Path

from ..common.assets import read_text
from .words import WORDS

# ARPAbet → inventory phonemes; vowels carry a stress digit: 1 — primary (level 1).
ARPABET: dict[str, tuple[str, ...]] = {
    "AA": ("a",),
    "AE": ("æ",),
    "AH": ("a",),  # unstressed AH0 is [ə] (``REDUCED``)
    "AO": ("o",),
    "AW": ("a", "ʊ"),
    "AY": ("a", "ɪ"),
    "EH": ("e",),
    "ER": ("ə", "ɹ"),
    "EY": ("e", "ɪ"),
    "IH": ("ɪ",),
    "IY": ("i",),
    "OW": ("o", "ʊ"),
    "OY": ("o", "ɪ"),
    "UH": ("ʊ",),
    "UW": ("u",),
    "B": ("b",),
    "CH": ("tʃ",),
    "D": ("d",),
    "DH": ("ð",),
    "F": ("f",),
    "G": ("ɡ",),
    "HH": ("h",),
    "JH": ("dʒ",),
    "K": ("k",),
    "L": ("l",),
    "M": ("m",),
    "N": ("n",),
    "NG": ("ŋ",),
    "P": ("p",),
    "R": ("ɹ",),
    "S": ("s",),
    "SH": ("ʂ",),
    "T": ("t",),
    "TH": ("θ",),
    "V": ("v",),
    "W": ("w",),
    "Y": ("j",),
    "Z": ("z",),
    "ZH": ("ʐ",),
}
# Unstressed variants: AH0 is a neutral [ə].
REDUCED: dict[str, tuple[str, ...]] = {"AH0": ("ə",)}


def parse(lines: str | list[str]) -> dict[str, tuple[str, ...]]:
    """Dictionary lines → {word: ARPAbet}; the first variant of each word."""
    out: dict[str, tuple[str, ...]] = {}
    for line in lines.splitlines() if isinstance(lines, str) else lines:
        line = line.split("#", 1)[0]  # trailing comment
        if not line.strip() or line.startswith(";;;"):
            continue
        word, *phones = line.split()
        word = word.lower().replace("'", "")  # don't → dont, as after cleanup
        if word.endswith(")") or word in out:
            continue
        out[word] = tuple(phones)
    return out


LEXICON: dict[str, tuple[str, ...]] = parse(WORDS)


def use(path: str | Path) -> int:
    """Load a dictionary from a file (extends the built-in one: built-in words, including weak
    forms of function words, stay as they are); returns the number of words."""
    text = read_text(path, encoding="latin-1")
    for word, codes in parse(text).items():
        LEXICON.setdefault(word, codes)
    return len(LEXICON)
