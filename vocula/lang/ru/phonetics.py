"""Russian phonetics: stressed words → phonemes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from .inventory import (
    OBSTRUENTS,
    SOFT,
    VOICED_PARTNER,
    VOICELESS,
    VOICELESS_PARTNER,
    VOWEL_SET,
)
from .pronunciation import ENCLITICS, NONREDUCING, PROCLITICS, spoken_spelling

MARK = "+"

UnitPhone = tuple[str, int, int]  # (phoneme, stress 0/1, unit index within the group)
Phone = tuple[str, int]  # (phoneme, stress 0/1)

# --- written units --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Unit:
    """Written unit: a word or its part after a hyphen.

    Compared by identity: callers keep per-unit data keyed by ``id``.
    """

    text: str  # lower-case letters and "+" before the stressed vowel
    key: str  # the same letters without "+"
    hyphen: bool  # the unit follows a hyphen: кто-то, скажи-ка
    stressed: bool  # has "+" or «ё»: host of the phonetic word


def make_unit(text: str, hyphen: bool = False) -> Unit:
    """Unit from a ready reading (letters and "+"), no cleaning."""
    key = text.replace(MARK, "")
    return Unit(text, key, hyphen, MARK in text or "ё" in key)


_VOWEL_LETTERS = frozenset("аеёиоуыэюя")
_NOT_LETTER = re.compile(r"[^а-яё+]")
_LOOSE_MARK = re.compile(r"\+(?![аеёиоуыэюя])")


def split_units(word: str) -> list[Unit]:
    """Units of a word: hyphen-separated parts without stray characters and without "+" that
    is not before a vowel.

    Empty parts are skipped, but a part after a hyphen stays "hyphenated" (``-то``).
    """
    units: list[Unit] = []
    for index, part in enumerate(word.lower().split("-")):
        text = _LOOSE_MARK.sub("", _NOT_LETTER.sub("", part))
        if text.replace(MARK, ""):
            units.append(make_unit(text, index > 0))
    return units


def _leans_left(unit: Unit, previous: Unit) -> bool:
    """An unstressed unit attaches to the phonetic word on its left, whose last unit is
    ``previous``."""
    if unit.hyphen or unit.key in ENCLITICS:
        return True
    return previous.stressed and previous.key in PROCLITICS


def group_units(units: Sequence[Unit]) -> list[list[Unit]]:
    """Group units into phonetic words: a stressed host with its clitics."""
    groups: list[list[Unit]] = []
    waiting: list[Unit] = []  # unstressed units waiting for a host on the right
    for unit in units:
        if unit.stressed:
            groups.append([*waiting, unit])
            waiting = []
        elif not waiting and groups and _leans_left(unit, groups[-1][-1]):
            groups[-1].append(unit)
        else:
            waiting.append(unit)
    if waiting:
        if groups:
            groups[-1].extend(waiting)
        else:
            groups.append(waiting)
    return groups


# --- letters → sounds -----------------------------------------------------------------------

_QUALITY: dict[str, str] = dict(zip("аяоёуюэеыи", "aaoouueeɨi", strict=True))
_CONSONANT: dict[str, str] = {
    letter: phone
    for letter, phone in zip(
        "бвгджзйклмнпрстфхцчшщ",
        ("b", "v", "ɡ", "d", "ʐ", "z", "j", "k", "l", "m", "n", "p", "r", "s", "t", "f", "x")
        + ("ts", "tɕ", "ʂ", "ɕ"),
        strict=True,
    )
}
_SOFTENERS = frozenset("еёиюяь")  # soften the preceding paired consonant
_IOTATED = frozenset("яюеё")  # yield [j] when no consonant precedes
_SIGNS = frozenset("ьъ")
_HIATUS_BEFORE = frozenset("аяи")  # stressed vowels after which «о» is not reduced
_HARD_ONLY = frozenset("жшц")  # after these «и» → [ɨ]
# soft sounds: soft pairs and the always-soft [tɕ ɕ j]
_PALATAL: frozenset[str] = frozenset(SOFT.values()) | {"tɕ", "ɕ", "j"}
# «е» read as «э» after a consonant: a loanword sign (интернет, тест)
_HARD_E = re.compile(r"[бвгджзклмнпрстфхц]\+?э")

# What precedes a vowel within a unit.
_OPEN = ""  # no consonant: unit start, after a vowel, after ь/ъ without [j]
_AFTER_SOFT = "soft"  # after a soft consonant or [j]
_AFTER_HARD = "hard"  # after a hard one; «э» after ж ш ц
_AFTER_HUSH = "hush"  # after ж ш ц


@dataclass(slots=True)
class _Sound:
    """A sound of the phonetic word while rules are applied."""

    phone: str
    letter: str  # source letter; empty for an inserted [j]
    unit: int  # unit index in the group
    stressed: bool = False
    keep: bool = False  # unstressed vowel is not reduced
    after: str = _OPEN  # for a vowel: what precedes it (_OPEN, _AFTER_*)
    last_vowel: bool = False  # last vowel of its unit
    first: bool = False  # first sound of its unit
    final: bool = False  # last sound of its unit
    loan: bool = False  # unit with a hard «е» after a consonant


def _split_marks(text: str) -> tuple[str, list[int]]:
    """Letters and "+" positions (index of the letter the mark precedes)."""
    letters: list[str] = []
    marks: list[int] = []
    for char in text:
        if char == MARK:
            marks.append(len(letters))
        else:
            letters.append(char)
    return "".join(letters), marks


@lru_cache(maxsize=1 << 16)
def _spoken_form(text: str) -> tuple[str, frozenset[int], bool]:
    """Reading of a unit: letters after the orthographic layer, stressed letter indices and
    a loanword flag.

    If the layer rewrote the word, "+" belongs to the nearest vowel on its right and moves to the
    vowel with the same ordinal number. Without "+", the letters «ё» count as stressed.
    """
    letters, marks = _split_marks(text)
    spoken = spoken_spelling(letters)
    if spoken == letters:
        loan = _HARD_E.search(text) is not None
    else:
        before = [sum(c in _VOWEL_LETTERS for c in letters[:m]) for m in marks]
        total = sum(c in _VOWEL_LETTERS for c in letters)
        vowels = [i for i, c in enumerate(spoken) if c in _VOWEL_LETTERS]
        marks = [vowels[n] for n in sorted(set(before)) if n < min(total, len(vowels))]
        letters = spoken
        loan = _HARD_E.search(letters) is not None  # "+" only stands before vowels
    if marks:
        stressed = frozenset(marks)
    else:
        stressed = frozenset(i for i, c in enumerate(letters) if c == "ё")
    return letters, stressed, loan


def _letters_to_sounds(letters: str, stressed: frozenset[int], unit: int) -> list[_Sound]:
    """Sounds of one unit before assimilation and reduction rules."""
    sounds: list[_Sound] = []
    for index, letter in enumerate(letters):
        prev = letters[index - 1] if index else ""
        follow = letters[index + 1] if index + 1 < len(letters) else ""
        phone = _CONSONANT.get(letter)
        if phone is not None:
            if follow in _SOFTENERS:
                phone = SOFT.get(phone, phone)
            sounds.append(_Sound(phone, letter, unit))
            continue
        quality = _QUALITY.get(letter)
        if quality is None:  # ь, ъ
            continue
        if prev in _HARD_ONLY:
            after = _AFTER_HARD if letter == "э" else _AFTER_HUSH
            quality = "ɨ" if letter == "и" else quality
        elif prev in _CONSONANT:
            after = _AFTER_SOFT if sounds[-1].phone in _PALATAL else _AFTER_HARD
        elif letter in _IOTATED or (prev in _SIGNS and letter in ("и", "о")):
            sounds.append(_Sound("j", "", unit))
            after = _AFTER_SOFT
        else:
            after = _OPEN
        accent = index in stressed
        sounds.append(
            _Sound(quality, letter, unit, accent, keep=letter == "ё" and not accent, after=after)
        )
    vowels = [sound for sound in sounds if sound.phone in VOWEL_SET]
    if vowels:
        vowels[-1].last_vowel = True
    if sounds:
        sounds[0].first = True
        sounds[-1].final = True
    return sounds


def _keep_hiatus_o(fresh: Sequence[_Sound], hyphen: bool) -> None:
    """Unstressed «о» after a vowel stays [o] at the end of a word (в+идео, Т+окио) and right
    after stressed «а», «я», «и» (х+аос, пер+иод): reduced, it merges with that vowel. Inside
    compounds (аудиоформ+ат) and after a prefix (н+еоткуда) it is reduced as usual."""
    for left, sound in zip(fresh, fresh[1:], strict=False):
        if sound.letter != "о" or sound.stressed or left.phone not in VOWEL_SET:
            continue
        if (sound.final and not hyphen) or (left.stressed and left.letter in _HIATUS_BEFORE):
            sound.keep = True


def _collect(group: Sequence[Unit]) -> list[_Sound]:
    """Sounds of all units in the group, adjusted at unit boundaries."""
    sounds: list[_Sound] = []
    for number, unit in enumerate(group):
        letters, stressed, loan = _spoken_form(unit.text)
        fresh = _letters_to_sounds(letters, stressed, number)
        full_o = unit.key in NONREDUCING and not unit.hyphen
        for sound in fresh:
            sound.loan = loan
            if full_o and sound.phone == "o":
                sound.keep = True
        _keep_hiatus_o(fresh, unit.hyphen)
        if fresh and sounds and fresh[0].phone in VOWEL_SET:
            tail = sounds[-1].phone
            if tail not in VOWEL_SET and tail not in _PALATAL:  # к игре, в огороде
                fresh[0].after = _AFTER_HARD
                if fresh[0].phone == "i":
                    fresh[0].phone = "ɨ"
        sounds.extend(fresh)
    return sounds


# --- consonants ------------------------------------------------------------------------------

_G_TO_X = {"ɡ": "x", "ɡʲ": "xʲ"}
_VELAR_NEXT = frozenset(("k", "kʲ", "tɕ"))


def _g_before_velar(sounds: list[_Sound]) -> None:
    """«г» before [k kʲ tɕ] of its own unit → [x] of the same softness."""
    for left, right in zip(sounds, sounds[1:], strict=False):
        if left.phone in _G_TO_X and right.phone in _VELAR_NEXT and left.unit == right.unit:
            left.phone = _G_TO_X[left.phone]


def _voicing(sounds: list[_Sound]) -> None:
    """Obstruent voicing right to left; the end of the phonetic word devoices."""
    voiced: bool | None = False  # what the nearest obstruent on the right needs; None: not one
    for sound in reversed(sounds):
        if sound.phone not in OBSTRUENTS:
            voiced = None
            continue
        if voiced is not None:
            partner = VOICED_PARTNER if voiced else VOICELESS_PARTNER
            sound.phone = partner.get(sound.phone, sound.phone)
        if sound.letter != "в":
            voiced = sound.phone not in VOICELESS


_N_SOFT_BEFORE = frozenset(("tɕ", "ɕ"))
_SZ_SOFT_BEFORE = frozenset(("tʲ", "dʲ", "nʲ"))


def _softening(sounds: list[_Sound]) -> None:
    """Softening from the next soft consonant, right to left (softening can chain)."""
    for index in range(len(sounds) - 2, -1, -1):
        sound, right = sounds[index], sounds[index + 1]
        soft = SOFT.get(sound.phone)
        if soft is None:
            continue
        if right.phone == soft:
            sound.phone = soft
        elif sound.unit == right.unit:
            if sound.phone == "n":
                inside = right.phone in _N_SOFT_BEFORE
            elif sound.phone in ("s", "z"):
                inside = right.phone in _SZ_SOFT_BEFORE and not (sound.first or sound.loan)
            else:
                inside = False
            if inside:
                sound.phone = soft


def _pairs(lefts: str, rights: str, result: str) -> dict[tuple[str, str], str]:
    return {(a, b): result for a in lefts.split() for b in rights.split()}


# within a unit: consonant pair → one (сч, сщ, шч → щ; сш → ш; зж → ж; тц, дц → ц; тч → ч)
_FUSE: dict[tuple[str, str], str] = {
    **_pairs("s sʲ ʂ", "tɕ ɕ", "ɕ"),
    **_pairs("s sʲ", "ʂ", "ʂ"),
    **_pairs("z zʲ", "ʐ", "ʐ"),
    **_pairs("t tʲ d dʲ", "ts", "ts"),
    **_pairs("t tʲ d dʲ", "tɕ", "tɕ"),
}
# across units: consonant pair → new left one, the right stays (с шумом, с чем, из жести)
_ACROSS: dict[tuple[str, str], str] = {
    **_pairs("s sʲ", "ʂ", "ʂ"),
    **_pairs("z zʲ", "ʐ", "ʐ"),
    **_pairs("s sʲ ʂ", "ɕ tɕ", "ɕ"),
}


def _fuse(sounds: list[_Sound]) -> list[_Sound]:
    """Fusion of adjacent consonants (within a unit) and place assimilation (across units)."""
    kept: list[_Sound] = []
    for sound in sounds:
        last = kept[-1] if kept else None
        if last is None or last.phone in VOWEL_SET or sound.phone in VOWEL_SET:
            kept.append(sound)
            continue
        pair = (last.phone, sound.phone)
        if last.unit != sound.unit:
            last.phone = _ACROSS.get(pair, last.phone)
        elif sound.phone == last.phone:
            continue
        elif pair in _FUSE:
            last.phone = _FUSE[pair]
            continue
        kept.append(sound)
    return kept


# --- vowels ----------------------------------------------------------------------------------

_PRE_FIRST = 1  # first pretonic syllable
_PRE_FAR = 2  # further pretonic syllables
_POST = 3  # post-tonic syllables
_STABLE = frozenset(("u", "i", "ɨ"))  # unchanged when unstressed


def _reduced(vowel: _Sound, place: int, soft_next: bool, before_final_je: bool) -> str:
    """Unstressed vowel at position ``place``."""
    quality, after = vowel.phone, vowel.after
    if quality in _STABLE:
        return quality
    hush_final = vowel.final and after == _AFTER_HUSH
    soft_je = before_final_je and after in (_AFTER_SOFT, _AFTER_HUSH)
    if quality == "e" and place == _POST and (hush_final or soft_je):
        return "ə"  # на крыше, платье
    if after == _AFTER_SOFT:
        # [ə] in the last post-tonic syllable (тётя, вишням), otherwise [i] (память, часы)
        final_a = quality == "a" and place == _POST and vowel.last_vowel and not soft_next
        return "ə" if final_a else "i"
    if quality == "e":  # initial «э» and the hard «е» of loanwords stay [e]
        return "ɨ" if after == _AFTER_HUSH else "e"
    if place == _PRE_FIRST or (place == _PRE_FAR and after == _OPEN):
        return "ɐ"
    return "ə"


def _reduction(sounds: list[_Sound]) -> None:
    """Reduce unstressed vowels relative to the first stressed one; leave stressless words alone."""
    vowels = [index for index, sound in enumerate(sounds) if sound.phone in VOWEL_SET]
    accent = next((index for index in vowels if sounds[index].stressed), None)
    if accent is None:  # clitics only
        return
    nearest = max((index for index in vowels if index < accent), default=None)
    for index in vowels:
        vowel = sounds[index]
        if vowel.stressed or vowel.keep:
            continue
        place = _POST if index > accent else _PRE_FIRST if index == nearest else _PRE_FAR
        right = sounds[index + 1] if index + 1 < len(sounds) else None
        soft_next = right is not None and right.phone in _PALATAL
        je = (
            index + 2 < len(sounds)
            and sounds[index + 1].phone == "j"
            and sounds[index + 2].final
            and sounds[index + 2].letter == "е"
            and sounds[index + 2].unit == vowel.unit
        )
        vowel.phone = _reduced(vowel, place, soft_next, je)


# --- public functions -------------------------------------------------------------------------


def group_phones(group: Sequence[Unit]) -> tuple[UnitPhone, ...]:
    """Phonemes of one phonetic word: ``(phoneme, stress, unit index in the group)``."""
    sounds = _collect(group)
    _g_before_velar(sounds)
    _voicing(sounds)
    _softening(sounds)
    sounds = _fuse(sounds)
    _reduction(sounds)
    return tuple((sound.phone, int(sound.stressed), sound.unit) for sound in sounds)


def phrase_phones(words: Sequence[str]) -> list[list[Phone]]:
    """Phonetic words of a phrase: a list of ``(phoneme, stress)`` per word.

    ``words`` are the phrase words without punctuation, with "+" and «ё». Phonetic words with no
    sounds are not returned.
    """
    units = [unit for word in words for unit in split_units(word)]
    out: list[list[Phone]] = []
    for group in group_units(units):
        phones = group_phones(group)
        if phones:
            out.append([(phone, stress) for phone, stress, _ in phones])
    return out
