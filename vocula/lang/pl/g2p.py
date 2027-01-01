"""Polish: letters → phonemes and stress."""

from __future__ import annotations

from collections.abc import Sequence

from ..common.rules import (
    SOFT,
    VOICED_PAIR,
    VOICELESS_PAIR,
    Phones,
    emit,
    mark,
    units,
    voicing,
)

VOWEL_LETTERS = "aąeęioóuy"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɨ"})
_DIGRAPHS = ("sz", "cz", "rz", "dż", "dź", "dz", "ch")
_SOFT_SIBILANTS = {"s": "ɕ", "c": "tɕ", "z": "ʑ", "dz": "dʑ", "n": "nʲ"}
_SIMPLE: dict[str, tuple[str, ...]] = {
    "a": ("a",),
    "e": ("e",),
    "i": ("i",),
    "o": ("o",),
    "ó": ("u",),
    "u": ("u",),
    "y": ("ɨ",),
    "b": ("b",),
    "c": ("ts",),
    "ć": ("tɕ",),
    "ch": ("x",),
    "cz": ("tʃ",),
    "d": ("d",),
    "dz": ("dz",),
    "dź": ("dʑ",),
    "dż": ("dʒ",),
    "f": ("f",),
    "g": ("ɡ",),
    "h": ("x",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "ł": ("w",),
    "m": ("m",),
    "n": ("n",),
    "ń": ("nʲ",),
    "p": ("p",),
    "q": ("k",),
    "r": ("r",),
    "rz": ("ʐ",),
    "s": ("s",),
    "ś": ("ɕ",),
    "sz": ("ʂ",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "z": ("z",),
    "ź": ("ʑ",),
    "ż": ("ʐ",),
}
_NASAL_BEFORE: dict[str, str] = {
    **dict.fromkeys(("b", "p"), "m"),
    **dict.fromkeys(("t", "d", "c", "cz", "dz", "dż"), "n"),
    **dict.fromkeys(("k", "g"), "ŋ"),
    **dict.fromkeys(("ć", "dź"), "nʲ"),
}
_VOICELESS = frozenset({"p", "t", "k", "f", "s", "ʂ", "ɕ", "x", "ts", "tʃ", "tɕ", "pʲ", "kʲ"})
UNSTRESSED: frozenset[str] = frozenset(
    (
        *("w", "z", "we", "ze", "do", "na", "o", "od", "po", "za", "u", "i", "a", "się", "że"),
        *("by", "czy", "bo", "lub", "ani", "nad", "pod", "przed", "przez", "bez", "dla", "ku"),
    )
)
_ANTEPENULTIMATE = (
    *("yka", "ika", "yki", "iki", "yce", "ice", "ykę", "ikę", "yką", "iką", "yko", "iko"),
    *("liśmy", "liście", "łyśmy", "łyście"),
)


def _nuclei(word: str) -> list[int]:
    """Positions of syllabic vowels: i before a vowel after a consonant is a softness sign."""
    out = []
    for i, char in enumerate(word):
        if char not in VOWEL_LETTERS:
            continue
        after = word[i + 1] if i + 1 < len(word) else ""
        if char == "i" and i and word[i - 1] not in VOWEL_LETTERS and after in tuple(VOWEL_LETTERS):
            continue
        out.append(i)
    return out


def stress(word: str) -> str:
    """Word with «+»: penultimate syllable, antepenultimate for -yka and -liśmy."""
    if word in UNSTRESSED:
        return word
    nuclei = _nuclei(word)
    if not nuclei:
        return word
    back = 3 if len(nuclei) > 2 and word.endswith(_ANTEPENULTIMATE) else 2
    return mark(word, nuclei[-min(back, len(nuclei))])


def _nasal(vowel: str, following: str, final: bool) -> tuple[str, ...]:
    if final:
        return (vowel,) if vowel == "e" else (vowel, "w")
    nasal = _NASAL_BEFORE.get(following)
    if nasal is None:
        return (vowel,) if following in ("l", "ł") else (vowel, "w")
    return (vowel, nasal)


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading, _DIGRAPHS)
    letters = [piece for piece, _ in parts]
    out: Phones = []
    rz: set[int] = set()  # positions of [ʐ] from rz and [v] from w: devoiced after voiceless
    for i, (piece, stressed) in enumerate(parts):
        after = letters[i + 1] if i + 1 < len(letters) else ""
        if piece in ("ą", "ę"):
            vowel = "o" if piece == "ą" else "e"
            emit(out, _nasal(vowel, after, not after), stressed, _VOWELS)
            continue
        soft_sign = after[:1] in tuple(VOWEL_LETTERS)
        if piece == "i" and i and letters[i - 1][-1] not in VOWEL_LETTERS and soft_sign:
            continue  # softness sign
        sound = _SIMPLE.get(piece, ())
        if after == "i" and sound:
            if piece in _SOFT_SIBILANTS:
                sound = (_SOFT_SIBILANTS[piece],)
            elif sound[-1] in SOFT and piece not in ("r", "rz", "sz", "cz", "ł"):
                sound = (*sound[:-1], SOFT[sound[-1]])
        if piece in ("rz", "w"):
            rz.add(len(out))
        emit(out, sound, stressed, _VOWELS)
    for index in sorted(rz):
        if 0 < index < len(out) and out[index - 1][0] in _VOICELESS:
            out[index] = (VOICELESS_PAIR.get(out[index][0], out[index][0]), out[index][1])
    return voicing(out, final=True, pairs={"x": "ɣ"})


_TO_VOICED = VOICED_PAIR | {"x": "ɣ"}
_TO_VOICELESS = {voiced: voiceless for voiceless, voiced in _TO_VOICED.items()}
_OBSTRUENTS = frozenset(_TO_VOICED) | frozenset(_TO_VOICELESS)
_PROCLITICS = {"w": ("v", "f"), "z": ("z", "s")}  # (voiced, voiceless)


def _transparent(spelling: str) -> int:
    """How many leading phonemes of a word do not trigger voicing: w and rz (wrzesień — two)."""
    if spelling.startswith("wrz"):
        return 2
    return int(spelling.startswith(("w", "rz")))


def _onset(spelling: str, word: Phones, following: bool | None) -> bool | None:
    """The voicing a word imposes on a preceding final obstruent: ``True`` — voiced, ``False`` —
    voiceless, ``None`` — none (a vowel or a sonorant). ``following`` — the same for the next
    word, seen through a word made of w or rz only (the proclitic w)."""
    rest = word[_transparent(spelling) :]
    if not rest:  # a silent word or the proclitic w: what follows decides
        return following
    first = rest[0][0]
    if first not in _OBSTRUENTS:
        return None
    return first in _TO_VOICELESS


def phrase(spellings: Sequence[str], words: Sequence[Phones]) -> list[Phones]:
    """Voicing across the words of one phrase (no pause between them): the final obstruents of a
    word take the voicing of the next word's first obstruent if it is voiced; the proclitics w z
    are voiceless only before a voiceless obstruent."""
    out = [list(word) for word in words]
    following: bool | None = None  # onset of the rest of the phrase
    for i in range(len(out) - 1, -1, -1):
        spelling, word = spellings[i].replace("+", ""), out[i]
        last = i == len(out) - 1
        if spelling in _PROCLITICS and len(word) == 1 and not last:
            voiced, voiceless = _PROCLITICS[spelling]
            word[0] = (voiceless if following is False else voiced, word[0][1])
        elif following and not last:
            end = len(word)
            while end and word[end - 1][0] in _OBSTRUENTS:
                end -= 1
            for k in range(end, len(word)):
                word[k] = (_TO_VOICED.get(word[k][0], word[k][0]), word[k][1])
        following = _onset(spelling, word, following)
    return out
