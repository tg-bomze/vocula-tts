"""Italian: letters → phonemes and stress."""

from __future__ import annotations

import re

from ..common.lexicon import StressLexicon
from ..common.rules import Phones, emit, mark, units

VOWEL_LETTERS = "aeiouàèéìíòóùú"
_ACCENTED = frozenset("àèéìíòóùú")
_PLAIN = {"à": "a", "è": "e", "é": "e", "ì": "i", "í": "i", "ò": "o", "ó": "o", "ù": "u", "ú": "u"}
_VOWELS = frozenset({"a", "e", "i", "o", "u"})
_FRONT = frozenset("eièéìí")
_SIMPLE: dict[str, tuple[str, ...]] = {
    "b": ("b",),
    "d": ("d",),
    "f": ("f",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "r": ("r",),
    "s": ("s",),
    "t": ("t",),
    "v": ("v",),
    "w": ("v",),
    "x": ("k", "s"),
    "y": ("i",),
    "h": (),
}
UNSTRESSED: frozenset[str] = frozenset(
    (
        *("il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "a", "da", "in", "con"),
        *("su", "per", "tra", "fra", "e", "o", "ma", "che", "se", "non", "mi", "ti", "si", "ci"),
        *("vi", "ne", "del", "della", "dello", "dei", "degli", "delle", "al", "alla", "allo"),
        *("ai", "agli", "alle", "dal", "dalla", "nel", "nella", "sul", "sulla", "col", "ed", "od"),
    )
)
# Hiatus in place of a falling diphthong: pa-u-ra.
HIATUS: frozenset[str] = frozenset(("paura", "paure", "maiuscolo", "laico", "eroico", "egoista"))
_ANTEPENULTIMATE_ENDINGS = (
    *("ico", "ica", "ici", "iche", "abile", "ibile", "evole", "abili", "ibili", "evoli"),
    *("issimo", "issima", "issimi", "issime", "esimo", "esima", "esimi", "esime", "udine"),
    *("agine", "igine", "logo", "loghi", "grafo", "grafi", "ometro", "ometri"),
)
# Exact words with the stress on i (not romantica, dinamica, anemico).
_PENULTIMATE = frozenset(
    (
        *("amico", "amica", "amici", "amiche", "nemico", "nemica", "nemici", "nemiche"),
        *("antico", "antica", "antichi", "antiche", "fatica", "fatiche", "formica", "formiche"),
        *("rubrica", "rubriche", "vescica", "ortica", "ortiche", "mendico", "mendichi"),
        *("felici", "infelici", "radici", "cornici", "vernici", "narici", "attrici", "matrici"),
        *("cicatrici", "uffici", "edifici", "sacrifici", "artifici", "benefici", "orifici"),
        *("direttrici", "autrici", "scrittrici", "lettrici", "pittrici", "conduttrici"),
        *("produttrici", "traduttrici", "nutrici", "motrici"),
    )
)
_FEMININE_PLURAL = re.compile(r"(?<!i)atrici$")  # imperatrici, lavatrici (not psichiatrici)
ANTEPENULTIMATE: frozenset[str] = frozenset(
    (
        *("subito", "tavolo", "camera", "macchina", "piccolo", "piccola", "numero", "albero"),
        *("popolo", "sabato", "pagina", "facile", "difficile", "utile", "telefono", "isola"),
        *("parlano", "vivono", "dicono", "fanno", "lavorano", "abitano", "essere", "prendere"),
        *("credere", "vivere", "leggere", "scrivere", "chiudere", "mettere", "vendere", "orfano"),
        *("ottimo", "pessimo", "ultimo", "unico", "medico", "giovane", "zucchero", "lacrima"),
        *("virgola", "secolo", "secoli", "dollaro", "dollari", "ettaro", "ettari", "numeri"),
        *("macchine", "tavoli", "piccoli", "piccole", "alberi", "popoli", "giovani", "pagine"),
        *("facili", "difficili", "utili", "telefoni", "isole", "ultima", "ultimi", "ultime"),
        *("chiocciola", "undici", "dodici", "tredici", "quindici", "sedici", "angolo", "regola"),
    )
)


def _silent_i(word: str, i: int) -> bool:
    """i after c g sc (and gl) before a vowel is only a softness sign."""
    if word[i] != "i" or i == 0 or i + 1 >= len(word) or word[i + 1] not in VOWEL_LETTERS:
        return False
    return word[i - 1] in "cg"


def _nuclei(word: str) -> list[int]:
    """Positions of syllabic vowels for stress: rising (piano) and falling (mai, euro)
    diphthongs are one syllable, silent i and u after q do not count. A one-syllable word with a
    glide before the vowel (mio, tuo, via) is read as two syllables stressed on i u."""
    out: list[int] = []
    glide = -1
    for i, char in enumerate(word):
        if char not in VOWEL_LETTERS or _silent_i(word, i):
            continue
        before = word[i - 1] if i else ""
        after = word[i + 1] if i + 1 < len(word) else ""
        if char == "u" and before == "q":
            continue
        if char in "iu" and after and after in VOWEL_LETTERS:
            glide = i
            continue
        if char in "iu" and before and before in "aeo" and word not in HIATUS:
            continue
        out.append(i)
    if len(out) == 1 and glide == out[0] - 1:
        out.insert(0, glide)
    return out


# Stress dictionary (``STRESSES.use(path)``: ``word<TAB>w+ord`` or ``word<TAB>IPA``).
STRESSES = StressLexicon(_nuclei)


def stress(word: str) -> str:
    """Word with «+» by the Italian stress rules (function words: no «+»)."""
    accented = next((i for i, char in enumerate(word) if char in _ACCENTED), None)
    if accented is not None:
        return mark(word, accented)
    if word in UNSTRESSED:
        return word
    known = STRESSES.stress(word)
    if known is not None:
        return known
    nuclei = _nuclei(word)
    if not nuclei:
        return word
    back = 2
    antepenultimate = word in ANTEPENULTIMATE or word.endswith(_ANTEPENULTIMATE_ENDINGS)
    penultimate = word in _PENULTIMATE or _FEMININE_PLURAL.search(word) is not None
    if len(nuclei) > 2 and antepenultimate and not penultimate:
        back = 3
    return mark(word, nuclei[-min(back, len(nuclei))])


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    parts = units(reading, ("gli", "gn", "sch", "sc", "ch", "gh", "qu"))
    letters = [piece for piece, _ in parts]
    word = "".join(letters)
    position = 0
    out: Phones = []
    for i, (piece, stressed) in enumerate(parts):
        index, position = position, position + len(piece)
        after = letters[i + 1] if i + 1 < len(letters) else ""
        front = bool(after) and after[0] in _FRONT
        if piece in VOWEL_LETTERS:
            if _silent_i(word, index):
                continue
            plain = _PLAIN.get(piece, piece)
            glide = plain in "iu" and not stressed and piece not in _ACCENTED and bool(after)
            glide = glide and after[0] in VOWEL_LETTERS
            if glide:
                emit(out, ("j" if plain == "i" else "w",), False, _VOWELS)
            else:
                emit(out, (plain,), stressed, _VOWELS)
            continue
        if piece == "c":
            sound: tuple[str, ...] = ("tʃ",) if front else ("k",)
        elif piece == "g":
            sound = ("dʒ",) if front else ("ɡ",)
        elif piece == "sc":
            sound = ("ʂ",) if front else ("s", "k")
        elif piece in ("ch", "sch"):
            sound = ("k",) if piece == "ch" else ("s", "k")
        elif piece == "gh":
            sound = ("ɡ",)
        elif piece == "gn":
            sound = ("nʲ",)
        elif piece == "gli":
            # gli before a vowel — [lʲ], otherwise [lʲi]
            sound = ("lʲ",) if after and after[0] in VOWEL_LETTERS else ("lʲ", "i")
        elif piece == "s" and after and after[0] in "bdglmnrv":
            sound = ("z",)  # sbaglio, smettere
        elif piece == "qu":
            sound = ("k", "w")
        elif piece == "z":
            sound = ("dz",) if index == 0 else ("ts",)
        else:
            sound = _SIMPLE.get(piece, ())
        emit(out, sound, stressed, _VOWELS)  # a doubled consonant yields two phonemes by itself
    return out
