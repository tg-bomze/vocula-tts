"""Pronunciation dictionaries for rule-based languages."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from .assets import read_text
from .rules import Phones, mark

STRESS = "ˈ"

# --- IPA → inventory phonemes ---

IPA_VOWELS = frozenset("aeiouyæøœɐɑɒɔəɘɛɜɞɤɨɪɯɵɶʉʊʌʏ")
_IPA_SKIP = frozenset("ˌ.‿͡ːˑ̯ʰ̪̠̞̝̟̹̜ʼ-()/[]")  # secondary stress, syllables, length, diacritics
_NASAL = "\u0303"
_SYLLABIC = "\u0329"

# Shared table: IPA symbol → phonemes. Languages refine it with their own (``ipa_table``).
IPA_COMMON: dict[str, tuple[str, ...]] = {
    **{c: (c,) for c in ("p", "b", "t", "d", "k", "f", "v", "s", "z", "m", "n", "l", "j")},
    **{c: (c,) for c in ("h", "w", "x", "ŋ", "θ", "ð", "ç", "ʁ", "ɣ", "ɦ", "r", "ɾ")},
    "ɡ": ("ɡ",),
    "g": ("ɡ",),
    "ʃ": ("ʂ",),
    "ʒ": ("ʐ",),
    "tʃ": ("tʃ",),
    "dʒ": ("dʒ",),
    "ts": ("ts",),
    "dz": ("dz",),
    "pf": ("p", "f"),
    "ʀ": ("ʁ",),
    "χ": ("x",),
    "ɲ": ("nʲ",),
    "ʎ": ("lʲ",),
    "ɫ": ("l",),
    "ɱ": ("m",),
    "ɴ": ("ŋ",),
    "ʋ": ("v",),
    "β": ("b",),
    "ʝ": ("j",),
    "ɥ": ("w",),
    "ʍ": ("w",),
    "ʔ": (),
    "ɹ": ("ɹ",),
    "a": ("a",),
    "ɑ": ("a",),
    "ɒ": ("o",),
    "ɔ": ("o",),
    "o": ("o",),
    "e": ("e",),
    "ɛ": ("e",),
    "i": ("i",),
    "ɪ": ("ɪ",),
    "u": ("u",),
    "ʊ": ("ʊ",),
    "y": ("ʏ",),
    "ʏ": ("ʏ",),
    "ø": ("ɵ",),
    "œ": ("ɵ",),
    "ɵ": ("ɵ",),
    "ɞ": ("ɵ",),
    "ə": ("ə",),
    "ɘ": ("ə",),
    "ɜ": ("ə",),
    "ɐ": ("ɐ",),
    "ʌ": ("a",),
    "æ": ("æ",),
    "ɨ": ("ɨ",),
    "ʉ": ("u",),
    "ɯ": ("ɨ",),
    "ɤ": ("ə",),
    "a" + _NASAL: ("ɑ̃",),
    "ɑ" + _NASAL: ("ɑ̃",),
    "ɐ" + _NASAL: ("ɑ̃",),
    "ɛ" + _NASAL: ("ɛ̃",),
    "e" + _NASAL: ("ɛ̃",),
    "œ" + _NASAL: ("ɛ̃",),
    "ɔ" + _NASAL: ("ɔ̃",),
    "o" + _NASAL: ("ɔ̃",),
    "i" + _NASAL: ("ĩ",),
    "u" + _NASAL: ("ũ",),
    "w" + _NASAL: ("w",),
    "j" + _NASAL: ("j",),
}


def ipa_table(overrides: Mapping[str, tuple[str, ...]] | None = None) -> dict[str, tuple[str, ...]]:
    """A language's IPA table: the shared one plus the language's overrides (NFD keys)."""
    table = {**IPA_COMMON, **(overrides or {})}
    return {unicodedata.normalize("NFD", key): value for key, value in table.items()}


def ipa_phones(
    ipa: str, table: Mapping[str, tuple[str, ...]], vowels: frozenset[str]
) -> str | None:
    """IPA transcription → dictionary phoneme string ("ˈ" before the stressed vowel); ``None``
    if the transcription has a symbol missing from the table. A syllabic sonorant (n̩) is
    [ə] + sonorant."""
    text = unicodedata.normalize("NFD", ipa).replace("'", STRESS)
    keep_palatal = "ʲ" in "".join(table)
    text = "".join(
        c for c in text if c not in _IPA_SKIP and c != " " and (keep_palatal or c != "ʲ")
    )
    longest = max(map(len, table))
    out: list[str] = []
    pending = False
    i = 0
    while i < len(text):
        char = text[i]
        if char == STRESS:
            pending = True
            i += 1
            continue
        if char == _SYLLABIC:
            if out:
                out.insert(len(out) - 1, (STRESS if pending else "") + "ə")
                pending = False
            i += 1
            continue
        for size in range(min(longest, len(text) - i), 0, -1):
            piece = text[i : i + size]
            if piece in table:
                break
        else:
            return None
        for phone in table[piece]:
            stressed = pending and phone in vowels
            out.append((STRESS if stressed else "") + phone)
            pending = pending and not stressed
        i += size
    return " ".join(out) if out else None


def ipa_nuclei(ipa: str) -> tuple[int, int] | None:
    """Syllable count of a transcription and the stressed one's index (from "ˈ"); ``None`` if
    unstressed. A syllable is a run of IPA vowels (a diphthong is one), a dot splits syllables."""
    count = 0
    stressed = -1
    previous = False
    for char in unicodedata.normalize("NFD", ipa).replace("'", "ˈ"):
        if char == "ˈ":
            stressed = count
            previous = False
            continue
        vowel = char in IPA_VOWELS
        if vowel and not previous:
            count += 1
        if char in ".ˌ ":
            previous = False
        elif vowel or char not in "\u0303\u032fːˑ":
            previous = vowel
    if stressed < 0 or stressed >= count:
        return None
    return count, stressed


def parse_phones(text: str, vowels: frozenset[str]) -> Phones:
    """``"ɡ ˈi f"`` → phonemes with stress level (1 on the stressed vowel)."""
    out: Phones = []
    for token in text.split():
        stressed = token.startswith(STRESS)
        phone = token.lstrip(STRESS)
        if stressed and phone not in vowels:
            raise ValueError(f"stress before a consonant: {text!r}")
        out.append((phone, int(stressed)))
    return out


class Lexicon:
    """Pronunciation dictionary: ``get(word)`` → phonemes or ``None``."""

    def __init__(
        self,
        vowels: Iterable[str],
        entries: Mapping[str, str] | str = "",
        ipa: Mapping[str, tuple[str, ...]] | None = None,
        default_stress: Callable[[str, list[str]], Phones] | None = None,
    ) -> None:
        """``ipa`` — the language's IPA table (for ``use(path, ipa=True)``);
        ``default_stress(word, phonemes)`` — stress for transcriptions without "ˈ" (by rule)."""
        self.vowels = frozenset(vowels)
        self.ipa = dict(ipa) if ipa is not None else ipa_table()
        self.default_stress = default_stress
        self.entries: dict[str, Phones] = {}
        self.skipped = 0
        if isinstance(entries, str):
            self.add_lines(entries.splitlines())
        else:
            for word, phones in entries.items():
                self.add(word, phones)

    def __contains__(self, word: object) -> bool:
        return word in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, word: str, phones: str) -> None:
        """Add a word (unless already present)."""
        self.entries.setdefault(word.lower(), parse_phones(phones, self.vowels))

    def _own(self, phones: str) -> Phones | None:
        """A line in dictionary format (space-separated inventory phonemes), or ``None``."""
        known = self.vowels | {phone for value in self.ipa.values() for phone in value}
        if any(token.lstrip(STRESS) not in known for token in phones.split()):
            return None
        try:
            return parse_phones(phones, self.vowels)
        except ValueError:
            return None

    def add_lines(self, lines: Iterable[str], source: str = "", ipa: bool | None = False) -> None:
        """Dictionary lines; ``ipa=None`` — per-line format: inventory phonemes or IPA."""
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            word, sep, phones = line.partition("\t")
            word = word.strip().lower()
            if not sep or not phones.strip():
                raise ValueError(f"{source}:{number}: expected a line 'word<TAB>phonemes'")
            own = self._own(phones) if ipa is None else None
            if own is not None:
                if self.default_stress is not None and not any(level for _, level in own):
                    # an auto-detected line without stress marks may be IPA that happens to use
                    # only inventory phonemes (WikiPron «ami» a m i): stress by the rule
                    own = self.default_stress(word, [phone for phone, _ in own])
                self.entries.setdefault(word, own)
                continue
            if ipa is not False:
                if " " in word or word in self.entries:
                    continue
                # "/ipa/, /ipa2/" — take the first variant, strip the slashes
                first = phones.split("\t")[0].split(",")[0].strip().strip("/")
                converted = ipa_phones(first, self.ipa, self.vowels)
                if converted is None:
                    self.skipped += 1
                    continue
                parsed = parse_phones(converted, self.vowels)
                if self.default_stress is not None and not any(level for _, level in parsed):
                    parsed = self.default_stress(word, [phone for phone, _ in parsed])
                self.entries[word] = parsed
                continue
            try:
                self.add(word, phones)
            except ValueError as error:
                raise ValueError(f"{source}:{number}: {error}") from None

    def use(self, path: str | Path, ipa: bool | None = None) -> int:
        """Load a dictionary file (extends the built-in one); returns the word count.
        The line format is auto-detected (``ipa=None``): inventory phonemes or IPA
        (``word<TAB>transcription``, ``word<TAB>/ipa/, /variant/``); ``ipa=True`` — IPA only,
        ``False`` — inventory phonemes only. Words with unknown IPA symbols are skipped
        (counted in ``skipped``). With auto-detection, a line without stress marks gets the
        stress by the rule (``default_stress``) in either format; to keep a word unstressed,
        load the file with ``ipa=False``."""
        path = Path(path)
        self.add_lines(read_text(path).splitlines(), str(path), ipa)
        return len(self.entries)

    def get(self, word: str) -> Phones | None:
        entry = self.entries.get(word)
        return list(entry) if entry is not None else None

    def stressed_syllable(self, word: str) -> int:
        """Stressed syllable index of a dictionary word (−1 — unstressed)."""
        syllable = 0
        for phone, level in self.entries.get(word, ()):
            if phone in self.vowels:
                if level:
                    return syllable
                syllable += 1
        return -1

    def syllables(self, word: str) -> int:
        return sum(phone in self.vowels for phone, _ in self.entries.get(word, ()))


def stress_by_rule(
    stress: Callable[[str], str], vowel_letters: str, vowels: Iterable[str]
) -> Callable[[str, list[str]], Phones]:
    """Stress for a dictionary transcription without "ˈ": the syllable comes from the language
    rule (``stress(word)`` places "+"), consecutive vowels form one syllable (a diphthong)."""
    vowel_set = frozenset(vowels)

    def apply(word: str, sounds: list[str]) -> Phones:
        marked = stress(word)
        position = marked.find("+")
        starts = vowel_groups(word, vowel_letters)
        # the run of vowel letters holding the stressed one («abati+á»: the run «iá»)
        syllable = sum(start <= position for start in starts) - 1 if position >= 0 else -1
        nuclei = [
            k
            for k, s in enumerate(sounds)
            if s in vowel_set and (k == 0 or sounds[k - 1] not in vowel_set)
        ]
        letters = len(starts)
        if syllable >= 0 and nuclei and letters != len(nuclei):
            syllable = proportional(syllable, letters, len(nuclei))
        target = nuclei[syllable] if 0 <= syllable < len(nuclei) else -1
        return [(s, int(k == target)) for k, s in enumerate(sounds)]

    return apply


class StressLexicon:
    """Stress dictionary: word → stressed syllable index among ``nuclei(word)``.

    File lines (``use``): ``word<TAB>сл+ово``, ``word<TAB>IPA`` (the stressed syllable from
    "ˈ") or a single word with the U+0301 stress mark after the stressed vowel (``молоко́``). A
    word with different stresses on different lines (a homograph) is dropped from ``entries``:
    its stress is decided by "+" in the text or by the rules. Its stresses are kept in
    ``alternatives``, so ``readings`` lists them (the data of a homograph model,
    ``vocula.homograph``).
    """

    def __init__(self, nuclei: Callable[[str], list[int]]) -> None:
        """``nuclei(word)`` — letter positions of syllabic vowels by the language rules."""
        self.nuclei = nuclei
        self.entries: dict[str, int] = {}
        self.ambiguous: set[str] = set()
        self.alternatives: dict[str, set[int]] = {}
        self.skipped = 0

    def __contains__(self, word: object) -> bool:
        return word in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def _put(self, word: str, syllable: int) -> None:
        if word in self.ambiguous:
            self.alternatives[word].add(syllable)
            return
        known = self.entries.setdefault(word, syllable)
        if known != syllable:
            del self.entries[word]
            self.ambiguous.add(word)
            self.alternatives[word] = {known, syllable}

    def add(self, word: str, marked: str) -> bool:
        """Add ``word`` from a spelling with "+" (``сл+ово``), with U+0301 (``сло́во``) or from an
        IPA transcription with "ˈ"; ``False`` — the stress could not be matched to syllables."""
        word = _apostrophe(word.lower())
        nuclei = self.nuclei(word)
        marked = _apostrophe(marked.lower())
        if _ACUTE in marked:
            position = marked.index(_ACUTE) - 1
            marked = marked[:position] + "+" + marked[position:].replace(_ACUTE, "")
        if "+" in marked:
            position = marked.index("+")
            syllable = sum(1 for index in nuclei if index < position)
            if marked.replace("+", "") != word or syllable >= len(nuclei):
                return False
        else:
            found = ipa_nuclei(marked)
            if found is None or found[0] != len(nuclei):
                return False
            syllable = found[1]
        self._put(word, syllable)
        return True

    def use(self, path: str | Path) -> int:
        """Load a stress dictionary file; returns the word count. Multi-word entries and words
        whose stress did not match their syllables are skipped (counted in ``skipped``)."""
        path = Path(path)
        for line in read_text(path).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            word, sep, value = line.partition("\t")
            word, value = word.strip(), value.split("\t")[0].strip()
            if not sep:  # a single word with U+0301
                if _ACUTE not in word:
                    continue
                word, value = word.replace(_ACUTE, ""), word
            if not word or not value or " " in word:
                continue
            if not self.add(word, value):
                self.skipped += 1
        return len(self.entries)

    def stress(self, word: str) -> str | None:
        """The word with "+" from the dictionary, or ``None``."""
        syllable = self.entries.get(_apostrophe(word))
        if syllable is None:
            return None
        nuclei = self.nuclei(word)
        return mark(word, nuclei[syllable]) if syllable < len(nuclei) else None

    def readings(self, word: str) -> tuple[str, ...]:
        """Every stress of the word with "+": one for a known word, several for a homograph, none
        for a word the dictionary lacks."""
        key = _apostrophe(word)
        if key in self.entries:
            syllables = [self.entries[key]]
        else:
            syllables = sorted(self.alternatives.get(key, ()))
        nuclei = self.nuclei(word)
        return tuple(mark(word, nuclei[s]) for s in syllables if s < len(nuclei))

    def text_readings(self, text: str) -> list[tuple[int, int, tuple[str, ...]]]:
        """``(start, end, readings)`` of the words of ``text`` the dictionary knows (the
        ``Language.stress_readings`` hook of rule-based languages); words with "+" are skipped."""
        out: list[tuple[int, int, tuple[str, ...]]] = []
        for match in _TEXT_WORD.finditer(text):
            if "+" in match.group() or _ACUTE in match.group():
                continue
            readings = self.readings(match.group().lower())
            if readings:
                out.append((match.start(), match.end(), readings))
        return out


_ACUTE = "\u0301"
# a word with inner apostrophes; "+" and U+0301 stay inside it, so a marked word is skipped whole
_TEXT_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[+\u0301]|['’ʼ](?=[^\W\d_]))*")


def _apostrophe(word: str) -> str:
    """Word-internal apostrophe → "ʼ", as after text cleanup (Ukrainian, Belarusian)."""
    return word.replace("'", "ʼ").replace("’", "ʼ")


def vowel_groups(word: str, vowel_letters: str) -> list[int]:
    """Start positions of runs of vowel letters."""
    starts: list[int] = []
    previous = False
    for i, char in enumerate(word):
        vowel = char in vowel_letters
        if vowel and not previous:
            starts.append(i)
        previous = vowel
    return starts


def proportional(index: int, count: int, other: int) -> int:
    """Syllable ``index`` of ``count`` → index of ``other`` at the same relative position
    (syllable midpoint; the first and last are preserved)."""
    if other <= 0 or count <= 0:
        return -1
    if index >= count - 1:
        return other - 1
    if index <= 0:
        return 0
    return min(other - 1, max(0, round((index + 0.5) * other / count - 0.5)))


def mark_syllable(word: str, syllable: int, syllables: int, groups: list[int]) -> str:
    """The word with "+" before the vowel group of stressed ``syllable`` out of ``syllables``."""
    if syllable < 0 or not groups:
        return word
    if syllables != len(groups):
        syllable = proportional(syllable, syllables, len(groups))
    index = groups[min(syllable, len(groups) - 1)]
    return word[:index] + "+" + word[index:]
