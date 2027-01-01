"""German: letters → phonemes and stress."""

from __future__ import annotations

from ..common.lexicon import Lexicon, ipa_table, mark_syllable, stress_by_rule, vowel_groups
from ..common.rules import Phones, emit, mark, units, voicing

VOWEL_LETTERS = "aeiouäöüy"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɪ", "ʊ", "ɵ", "ʏ", "ə", "ɐ"})
_DIGRAPHS = (
    "tsch",
    "sch",
    "chr",
    "chs",
    "ch",
    "ck",
    "ph",
    "pf",
    "qu",
    "th",
    "tz",
    "ng",
    "nk",
    "ie",
    "ei",
    "ey",
    "ai",
    "ay",
    "eu",
    "äu",
    "au",
    "aa",
    "ee",
    "oo",
    "dt",
)
_DIPHTHONGS: dict[str, tuple[str, ...]] = {
    "ie": ("i",),
    "ei": ("a", "ɪ"),
    "ey": ("a", "ɪ"),
    "ai": ("a", "ɪ"),
    "ay": ("a", "ɪ"),
    "eu": ("o", "ɪ"),
    "äu": ("o", "ɪ"),
    "au": ("a", "ʊ"),
    "aa": ("a",),
    "ee": ("e",),
    "oo": ("o",),
}
_SIMPLE: dict[str, tuple[str, ...]] = {
    "tsch": ("tʃ",),
    "sch": ("ʂ",),
    "chr": ("k", "ʁ"),
    "chs": ("k", "s"),
    "nk": ("ŋ", "k"),
    "ck": ("k",),
    "ph": ("f",),
    "pf": ("p", "f"),
    "qu": ("k", "v"),
    "th": ("t",),
    "tz": ("ts",),
    "ng": ("ŋ",),
    "dt": ("t",),
    "b": ("b",),
    "c": ("k",),
    "d": ("d",),
    "f": ("f",),
    "g": ("ɡ",),
    "j": ("j",),
    "k": ("k",),
    "l": ("l",),
    "m": ("m",),
    "n": ("n",),
    "p": ("p",),
    "ß": ("s",),
    "t": ("t",),
    "v": ("f",),
    "w": ("v",),
    "x": ("k", "s"),
    "z": ("ts",),
}
_PREFIXES = ("zer", "ver", "ent", "emp", "miss", "be", "ge", "er")
# Prefixes after which st sp still start a syllable [ʂt ʂp]: aufstehen, Beispiel.
_SEPARABLE = ("auf", "aus", "an", "ein", "vor", "um", "ab", "zu", "unter", "über", "her", "hin")
# Words where these letters are no prefix: erstmals, bestmöglich, gestrig, abstrakt.
_WHOLE = ("erstm", "erstk", "erstl", "erstg", "erstb", "bestm", "bests", "gestrig", "abstra")
_WHOLE += ("abstin", "untersten", "unterster", "unterstes", "einstig", "einstm", "einstw")
_SEPARABLE += ("mit", "nach", "bei")
_STRESSED_SUFFIXES = (
    "ionen",
    "ion",
    "täten",
    "tät",
    "ieren",
    "iert",
    "erei",
    "ei",
    "ie",
    "ur",
    "uren",
    "ant",
    "anten",
    "ent",
    "enten",
    "ist",
    "isten",
    "ismus",
    "ik",
)
_REDUCED_ENDINGS = ("e", "en", "el", "em", "es", "et", "er", "ern", "erm", "ens")
UNSTRESSED: frozenset[str] = frozenset(
    (
        *("der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer"),
        *("und", "oder", "aber", "zu", "in", "im", "an", "am", "auf", "aus", "bei", "mit"),
        *("nach", "von", "vom", "vor", "zum", "zur", "für", "es", "sich", "ich", "du", "er"),
        *("sie", "wir", "ihr", "mich", "dich", "mir", "dir", "uns", "euch", "ist", "sind"),
        *("hat", "dass", "als", "wie", "so", "ja", "doch", "noch", "schon"),
    )
)

LEXICON = Lexicon(
    _VOWELS,
    {
        "kaffee": "k a f ˈe",
        "büro": "b ʏ ʁ ˈo",
        "hotel": "h o t ˈe l",
        "deutschland": "d ˈo ɪ tʃ l a n t",
        "vater": "f ˈa t ɐ",
        "vogel": "f ˈo ɡ ə l",
        "universität": "u n i v e ʁ z i t ˈe t",
        "musik": "m u z ˈi k",
        "physik": "f ʏ z ˈi k",
        "polizei": "p o l i ts ˈa ɪ",
        "danke": "d ˈa ŋ k ə",
        "heute": "h ˈo ɪ t ə",
        "jahr": "j ˈa ʁ",
        "familie": "f a m ˈi l j ə",
        "familien": "f a m ˈi l j ə n",
    },
)


# IPA dictionary (``LEXICON.use(path, ipa=True)``): ʁ r — [ʁ], diphthongs are two phonemes.
LEXICON.ipa = ipa_table({"r": ("ʁ",), "ɐ": ("ɐ",), "ɔʏ": ("o", "ɪ"), "ɔɪ": ("o", "ɪ")})


def _prefix(word: str) -> str:
    """Unstressed prefix, if a stem remains after it (not just an ending -en -e…)."""
    for prefix in _PREFIXES:
        rest = word[len(prefix) :]
        if not word.startswith(prefix) or len(rest) < 3:
            continue
        groups = vowel_groups(rest, VOWEL_LETTERS)
        if len(groups) > 1 or (groups and not rest.endswith(_REDUCED_ENDINGS)):
            return prefix
    return ""


def _stem_start(word: str, index: int) -> bool:
    """A stem starts at ``index``: verstehen, Gespräch, aufstehen (not einst, abstrakt)."""
    if index and word.startswith(_WHOLE):
        return False
    if index == 0 or index == len(_prefix(word)):
        return True
    return word[:index] in _SEPARABLE and len(word) - index > 3


def _syllables(word: str) -> list[int]:
    """Starts of vowel groups (digraphs ei au… are one group)."""
    return vowel_groups(word, VOWEL_LETTERS)


def stress(word: str) -> str:
    """Word with «+»: from the dictionary, else the first stem syllable or a stressed suffix."""
    if word in LEXICON:
        groups = _syllables(word)
        return mark_syllable(word, LEXICON.stressed_syllable(word), LEXICON.syllables(word), groups)
    if word in UNSTRESSED:
        return word
    groups = _syllables(word)
    if not groups:
        return word
    if len(groups) > 1:
        for suffix in _STRESSED_SUFFIXES:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                start = len(word) - len(suffix)
                inside = [g for g in groups if g >= start]
                if inside:
                    first = inside[0]
                    if suffix.startswith("ion"):
                        first = start + suffix.index("o")  # -ion: o is stressed
                    return mark(word, first)
        prefix = _prefix(word)
        after = [g for g in groups if g >= len(prefix)] if prefix else []
        if after:
            return mark(word, after[0])
    return mark(word, groups[0])


def _consonant_count(letters: list[str], start: int) -> int:
    count = 0
    for piece in letters[start:]:
        if piece[0] in VOWEL_LETTERS:
            break
        count += 2 if piece in ("ck", "tz", "pf", "ng", "nk", "chs", "dt") else 1
    return count


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``)."""
    word = reading.replace("+", "")
    entry = LEXICON.get(word)
    if entry is not None:
        return entry
    parts = units(reading, _DIGRAPHS)
    letters = [piece for piece, _ in parts]
    reduced_from = len(word)
    for ending in _REDUCED_ENDINGS:
        if word.endswith(ending) and len(word) > len(ending) + 1:
            reduced_from = min(reduced_from, len(word) - len(ending))
    prefix = _prefix(word) if word[:2] in ("be", "ge") else ""
    out: Phones = []
    position = 0
    for i, (piece, stressed) in enumerate(parts):
        index, position = position, position + len(piece)
        before = letters[i - 1] if i else ""
        after = letters[i + 1] if i + 1 < len(letters) else ""
        last = i == len(letters) - 1
        after_vowel = bool(after) and after[0] in VOWEL_LETTERS
        if piece in _DIPHTHONGS:
            emit(out, _DIPHTHONGS[piece], stressed, _VOWELS)
        elif piece in VOWEL_LETTERS:
            following = _consonant_count(letters, i + 1)
            final_consonant = following == 1 and i + 2 == len(letters) and after not in "rh"
            closed = after != "h" and (following >= 2 or final_consonant)
            if piece == "e" and not stressed and (index >= reduced_from or (prefix and index == 1)):
                if word.endswith("er") and index == len(word) - 2:
                    emit(out, ("ɐ",), False, _VOWELS)
                    continue
                emit(out, ("ə",), False, _VOWELS)
            elif piece == "i" and after[:1] == "o" and word.endswith(("ion", "ionen")):
                emit(out, ("j",), False, _VOWELS)  # -ion: [j o n]
            elif piece == "i":
                emit(out, ("ɪ",) if closed else ("i",), stressed, _VOWELS)
            elif piece == "u":
                emit(out, ("ʊ",) if closed else ("u",), stressed, _VOWELS)
            else:
                sound = {"ä": "e", "ö": "ɵ", "ü": "ʏ", "y": "ʏ"}.get(piece, piece)
                emit(out, (sound,), stressed, _VOWELS)
        elif piece == "h":
            if not before or (after_vowel and not (before and before[-1] in VOWEL_LETTERS)):
                emit(out, ("h",), False, _VOWELS)
        elif piece == "r":
            if before == "r":
                continue
            if word.endswith("er") and index == len(word) - 1 and out and out[-1][0] == "ɐ":
                continue
            vocalic = before and before[-1] in VOWEL_LETTERS and not after_vowel
            emit(out, ("ɐ",) if vocalic else ("ʁ",), False, _VOWELS)
        elif piece == "ch":
            back = before in ("a", "o", "u", "au", "aa", "oo")
            emit(out, ("x",) if back else ("ç",), False, _VOWELS)
        elif piece == "s":
            if after in ("p", "t") and _stem_start(word, index):
                emit(out, ("ʂ",), False, _VOWELS)  # also after the s of a prefix: Ausstellung
            elif before == "s":
                continue
            elif after_vowel and (index == 0 or (before and before[-1] in VOWEL_LETTERS + "lnmr")):
                emit(out, ("z",), False, _VOWELS)
            else:
                emit(out, ("s",), False, _VOWELS)
        elif piece == "g" and last and before == "i":
            emit(out, ("ç",), False, _VOWELS)
        elif (piece == "t" and after == "i" and word.endswith(("tion", "tionen"))) or (
            piece == "c" and after[:1] in ("e", "i", "ä", "y")
        ):
            emit(out, ("ts",), False, _VOWELS)
        elif piece == before and len(piece) == 1:
            continue  # doubled consonant
        else:
            emit(out, _SIMPLE.get(piece, ()), stressed, _VOWELS)
    return voicing(out, final=True, voice=False)


# Transcription without «ˈ» (Wiktionary dictionaries): the stressed syllable follows the rules.
LEXICON.default_stress = stress_by_rule(stress, VOWEL_LETTERS, _VOWELS)
