"""Spanish: letters → phonemes and stress."""

from __future__ import annotations

from collections.abc import Sequence

from ..common.rules import Phones, emit, mark, units

VOWEL_LETTERS = "aeiouáéíóúü"
_STRONG = frozenset("aeoáéóíú")
_ACCENTED = frozenset("áéíóú")
_PLAIN = {"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u"}
_VOWELS = frozenset({"a", "e", "i", "o", "u"})
_DIGRAPHS = ("ch", "ll", "rr", "qu")
_SIMPLE: dict[str, tuple[str, ...]] = {
    "ch": ("tʃ",),
    "ll": ("j",),
    "rr": ("r",),
    "qu": ("k",),
    "f": ("f",),
    "j": ("x",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "ñ": ("nʲ",),
    "p": ("p",),
    "s": ("s",),
    "t": ("t",),
    "w": ("w",),
    "x": ("k", "s"),
    "z": ("s",),
    "h": (),
}
UNSTRESSED: frozenset[str] = frozenset(
    (
        *("el", "la", "los", "las", "lo", "al", "del", "de", "a", "en", "con", "por", "para"),
        *("sin", "y", "e", "o", "u", "ni", "que", "si", "pero", "sino", "como", "cuando"),
        *("donde", "me", "te", "se", "nos", "os", "le", "les", "mi", "mis", "tu", "tus", "su"),
        *("sus", "un", "unos", "unas", "tan", "aunque", "porque", "pues", "hasta", "desde"),
    )
)
# Place names where x is [x].
_X_AS_J = ("méxic", "mexic", "texas", "texan", "oaxa")
_NASALS = frozenset({"m", "n", "nʲ", "ŋ"})


def _nuclei(word: str) -> list[list[int]]:
    """Syllable nuclei: groups of adjacent vowel letters (u after q and in gue gui is not one)."""
    groups: list[list[int]] = []
    previous = -2
    for i, char in enumerate(word):
        if char not in VOWEL_LETTERS or _silent_u(word, i):
            continue
        joined = (
            previous == i - 1 and groups and not (word[previous] in _STRONG and char in _STRONG)
        )
        if joined:
            groups[-1].append(i)
        else:
            groups.append([i])
        previous = i
    return groups


def _silent_u(word: str, i: int) -> bool:
    if word[i] != "u" or i == 0:
        return False
    after = word[i + 1] if i + 1 < len(word) else ""
    return word[i - 1] == "q" or (word[i - 1] == "g" and after in ("e", "i", "é", "í"))


def stress(word: str) -> str:
    """Word with «+» by the Spanish stress rules (function words: no «+»)."""
    accented = next((i for i, char in enumerate(word) if char in _ACCENTED), None)
    if accented is not None:
        return mark(word, accented)
    if word in UNSTRESSED:
        return word
    nuclei = _nuclei(word)
    if not nuclei:
        return word
    if word[-1] in VOWEL_LETTERS or word[-1] in "ns":
        nucleus = nuclei[-2] if len(nuclei) > 1 else nuclei[-1]
    else:
        nucleus = nuclei[-1]
    strong = [i for i in nucleus if word[i] in _STRONG]
    return mark(word, strong[0] if strong else nucleus[-1])


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading, _DIGRAPHS)
    letters = [piece for piece, _ in parts]
    word = "".join(letters)
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        before = letters[i - 1] if i else ""
        after = letters[i + 1] if i + 1 < len(letters) else ""
        after_vowel = bool(after) and after[0] in VOWEL_LETTERS
        prev_phone = out[-1][0] if out else ""
        if piece in VOWEL_LETTERS:
            index = len("".join(letters[:i]))
            if piece == "u" and _silent_u(word, index):
                continue
            plain = _PLAIN.get(piece, piece)
            # glide: before a vowel or after a strong one (in iu, ui the second is syllabic)
            glide = (
                plain in "iu"
                and piece not in _ACCENTED
                and not stressed
                and (after_vowel or (bool(before) and before[-1] in _STRONG))
            )
            if glide:
                emit(out, ("j" if plain == "i" else "w",), False, _VOWELS)
            else:
                emit(out, (plain,), stressed, _VOWELS)
        elif piece == "y":
            vocalic = not after_vowel and (not before or not after)  # conjunction y, rey, hoy
            emit(out, ("i",) if vocalic else ("j",), stressed, _VOWELS)
        elif piece in ("b", "v"):
            stop = not out or _stop("b", prev_phone)
            emit(out, ("b",) if stop else ("v",), stressed, _VOWELS)
        elif piece == "d":
            stop = not out or _stop("d", prev_phone)
            emit(out, ("d",) if stop else ("ð",), stressed, _VOWELS)
        elif piece == "g":
            if after and after[0] in "eiéí":
                emit(out, ("x",), stressed, _VOWELS)
            else:
                stop = not out or _stop("ɡ", prev_phone)
                emit(out, ("ɡ",) if stop else ("ɣ",), stressed, _VOWELS)
        elif piece == "c":
            soft = bool(after) and after[0] in "eiéí"
            if soft and before in ("s", "x"):
                continue  # escena, excelente: one [s]
            emit(out, ("s",) if soft else ("k",), stressed, _VOWELS)
        elif piece == "x" and (i == 0 or word.startswith(_X_AS_J)):
            emit(out, ("x",) if i else ("s",), stressed, _VOWELS)  # México; xilófono
        elif piece == "r":
            trill = not out or prev_phone in ("n", "l", "s")
            emit(out, ("r",) if trill else ("ɾ",), stressed, _VOWELS)
        else:
            emit(out, _SIMPLE.get(piece, ()), stressed, _VOWELS)
    return out


_LENITED = {"b": "v", "d": "ð", "ɡ": "ɣ"}


def _stop(phone: str, previous: str) -> bool:
    """b d g stay stops after a nasal, d also after l (``previous`` — the preceding phoneme)."""
    return previous in _NASALS or (phone == "d" and previous == "l")


def phrase(words: Sequence[Phones]) -> list[Phones]:
    """b d g at the start of a word inside a phrase (no pause before it) follow the previous
    word's last phoneme as inside a word: fricative [v ð ɣ] unless a nasal (or l for d)
    precedes; ``phones`` reads every word as if it started the phrase (a stop)."""
    out = [list(word) for word in words]
    previous = ""  # last phoneme of the phrase so far ("" — its start)
    for word in out:
        if word and previous and word[0][0] in _LENITED and not _stop(word[0][0], previous):
            word[0] = (_LENITED[word[0][0]], word[0][1])
        if word:
            previous = word[-1][0]
    return out
