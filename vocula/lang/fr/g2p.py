"""French: letters → phonemes and stress."""

from __future__ import annotations

from ..common.lexicon import Lexicon, ipa_table, vowel_groups
from ..common.rules import Phones, mark

VOWEL_LETTERS = "aeiouyàâæéèêëîïôœùûüÿ"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ʏ", "ɵ", "ə", "ɑ̃", "ɛ̃", "ɔ̃"})
_SILENT_FINAL = "sxztdpg"
_KEEP_ER = frozenset(("mer", "fer", "fier", "hier", "hiver", "cher", "amer", "super", "enfer"))
_LIQUID_E = frozenset(("ville", "villes", "mille", "milles", "tranquille", "lille"))
_PLURAL_SUBJECTS = frozenset(("ils", "elles", "quils", "quelles"))

LEXICON = Lexicon(
    _VOWELS,
    {
        "est": "e",
        "et": "e",
        "es": "e",
        "les": "l e",
        "des": "d e",
        "mes": "m e",
        "tes": "t e",
        "ses": "s e",
        "ces": "s e",
        "cest": "s e",
        "nest": "n e",
        "sest": "s e",
        "quest": "k e",
        "le": "l ə",
        "la": "l a",
        "de": "d ə",
        "du": "d ʏ",
        "un": "ɛ̃",
        "une": "ʏ n",
        "je": "ʐ ə",
        "me": "m ə",
        "te": "t ə",
        "se": "s ə",
        "ne": "n ə",
        "ce": "s ə",
        "que": "k ə",
        "qui": "k i",
        "au": "o",
        "aux": "o",
        "en": "ɑ̃",
        "on": "ɔ̃",
        "il": "i l",
        "ils": "i l",
        "elle": "e l",
        "elles": "e l",
        "nous": "n u",
        "vous": "v u",
        "tu": "t ʏ",
        "y": "i",
        "à": "a",
        "ou": "u",
        "où": "u",
        "chez": "ʂ e",
        "mon": "m ɔ̃",
        "ton": "t ɔ̃",
        "son": "s ɔ̃",
        "ma": "m a",
        "ta": "t a",
        "sa": "s a",
        "pas": "p ˈa",
        "plus": "p l ˈʏ s",
        "monsieur": "m ə s j ˈɵ",
        "femme": "f ˈa m",
        "fils": "f ˈi s",
        "oui": "w ˈi",
        "ok": "o k ˈe",
        "six": "s ˈi s",
        "dix": "d ˈi s",
        "huit": "w ˈi t",
        "sept": "s ˈe t",
        "vingt": "v ˈɛ̃",
        "vingts": "v ˈɛ̃",
        "cinq": "s ˈɛ̃ k",
        "neuf": "n ˈɵ f",
        "août": "ˈu t",
        "second": "s ə ɡ ˈɔ̃",
        "seconde": "s ə ɡ ˈɔ̃ d",
        "soixante": "s w a s ˈɑ̃ t",
        "bruxelles": "b ʁ ʏ s ˈe l",
    },
)
# IPA dictionary (``LEXICON.use(path, ipa=True)``): r — [ʁ], ɥ — [w]; without «ˈ» stress goes
# on the last full vowel (``_stress``, assigned below).
LEXICON.ipa = ipa_table({"r": ("ʁ",), "ɥ": ("w",)})
UNSTRESSED: frozenset[str] = frozenset(
    word for word in LEXICON.entries if LEXICON.stressed_syllable(word) < 0
)


def _core(word: str, plural_verb: bool = False) -> str:
    """Word without its silent ending; -er -ez -ed -et → «é»/«è» for reading."""
    groups = len(vowel_groups(word, VOWEL_LETTERS))
    if plural_verb and word.endswith("ent") and groups > 1:
        return word[:-3]
    if groups > 1 and word.endswith(("ez", "ed")):
        return word[:-2] + "é"
    if groups > 1 and word.endswith("er") and word not in _KEEP_ER:
        return word[:-2] + "é"
    if groups > 1 and word.endswith("et"):
        return word[:-2] + "è"
    core = word
    for _ in range(2):
        if len(core) > 2 and core[-1] in _SILENT_FINAL and core[-2:] not in ("ss",):
            core = core[:-1]
    if core.endswith("e") and len(vowel_groups(core, VOWEL_LETTERS)) > 1:
        core = core[:-1]  # silent final e
    return core


def _is_vowel(text: str, i: int) -> bool:
    return 0 <= i < len(text) and text[i] in VOWEL_LETTERS


def _read(word: str, plural_verb: bool = False) -> list[str]:
    """Word phonemes without stress."""
    w = _core(word, plural_verb)
    full = word
    out: list[str] = []
    i = 0
    n = len(w)

    def at(k: int) -> str:
        return w[k] if 0 <= k < n else ""

    def soft(k: int) -> bool:
        """c g before e i y (past the end of the stem we look at the full word: rouge, place)."""
        following = w[k + 1] if k + 1 < n else (full[k + 1] if k + 1 < len(full) else "")
        return following in ("e", "i", "y", "é", "è", "ê")

    def nasal_ok(k: int) -> bool:
        """After a nasal n/m, position k has neither a vowel nor a second n m."""
        return not _is_vowel(w, k + 1) and at(k + 1) not in ("n", "m")

    while i < n:
        c = w[i]
        rest = w[i:]
        # --- vowels ---
        if rest.startswith("eau"):
            out.append("o")
            i += 3
        elif rest.startswith(("ain", "aim", "ein", "eim")) and nasal_ok(i + 2):
            out.append("ɛ̃")
            i += 3
        elif rest.startswith("oin") and nasal_ok(i + 2):
            out += ["w", "ɛ̃"]
            i += 3
        elif rest.startswith("ien") and nasal_ok(i + 2):
            if out and out[-1] in _VOWELS:
                out.append("j")
            else:
                out.append("j")
            out.append("ɛ̃")
            i += 3
        elif c in "aeéâ" and at(i + 1) in ("n", "m") and nasal_ok(i + 1) and c != "é":
            out.append("ɑ̃")
            i += 2
        elif c in "iyu" and at(i + 1) in ("n", "m") and nasal_ok(i + 1):
            out.append("ɛ̃")
            i += 2
        elif c == "o" and at(i + 1) in ("n", "m") and nasal_ok(i + 1):
            out.append("ɔ̃")
            i += 2
        elif rest.startswith(("aill", "eill", "ouill", "euill")) or rest in (
            "ail",
            "eil",
            "ouil",
            "euil",
        ):
            vowel = rest[: rest.index("i")]
            out += [{"a": "a", "e": "e", "ou": "u", "eu": "ɵ"}[vowel], "j"]
            i += len(vowel) + (3 if rest[len(vowel) :].startswith("ill") else 2)
        elif rest.startswith(("au", "ô")):
            out.append("o")
            i += 1 if c == "ô" else 2
        elif rest.startswith(("ou", "où", "oû")):
            out.append("u")
            i += 2
        elif rest.startswith(("oi", "oî")):
            out += ["w", "a"]
            i += 2
        elif rest.startswith("oy") and _is_vowel(w, i + 2):
            out += ["w", "a", "j"]
            i += 2
        elif rest.startswith(("ai", "aî", "ei")):
            out.append("e")
            i += 2
        elif rest.startswith("ay") and _is_vowel(w, i + 2):
            out += ["e", "j"]
            i += 2
        elif rest.startswith(("eu", "œu")):
            out.append("ɵ")
            i += 2
        elif c == "œ":
            out.append("ɵ")
            i += 1
        elif rest.startswith("ui") and at(i - 1) not in ("q", "g"):
            out += ["w", "i"]
            i += 2
        elif rest.startswith("ill") and (i > 0 and _is_vowel(w, i - 1)):
            out.append("j")
            i += 3
        elif rest.startswith("ill") and full not in _LIQUID_E:
            out += ["i", "j"]
            i += 3
        elif c == "i" and at(i + 1) == "l" and i + 2 == n and _is_vowel(w, i - 1):
            out.append("j")  # travail, soleil
            i += 2
        elif c in "aàâ":
            out.append("a")
            i += 1
        elif c in "éèêë":
            out.append("e")
            i += 1
        elif c == "e":
            following = w[i + 1 :]
            consonants = len(following) - len(following.lstrip("bcdfghjklmnpqrstvwxzç"))
            consonants += following[:1] == "x"  # x is two sounds
            cluster = following[:2] in ("ch", "ph", "th", "gn") or (
                consonants >= 2 and following[1:2] in ("r", "l") and following[0] in "bcdfgptv"
            )
            if (consonants >= 2 and not cluster) or (consonants >= 1 and i + 1 + consonants == n):
                out.append("e")
            elif i + 1 == n and len(vowel_groups(w, VOWEL_LETTERS)) > 1:
                pass  # silent
            else:
                out.append("ə")
            i += 1
        elif c in "iîïy":
            if c == "y" and _is_vowel(w, i + 1) or c == "i" and _is_vowel(w, i + 1) and i > 0:
                out.append("j")
            else:
                out.append("i")
            i += 1
        elif c == "o":
            out.append("o")
            i += 1
        elif c in "uûü":
            if at(i - 1) in ("q", "g") and _is_vowel(w, i + 1):
                i += 1  # qu, gu before a vowel
                continue
            out.append("ʏ")
            i += 1
        # --- consonants ---
        elif rest.startswith("ch"):
            out.append("ʂ")
            i += 2
        elif rest.startswith("ph"):
            out.append("f")
            i += 2
        elif rest.startswith("th"):
            out.append("t")
            i += 2
        elif rest.startswith("gn"):
            out.append("nʲ")
            i += 2
        elif rest.startswith("qu") or c == "q":
            out.append("k")
            i += 2 if rest.startswith("qu") else 1
        elif rest.startswith("sc") and at(i + 2) in ("e", "i", "y", "é", "è", "ê"):
            out.append("s")
            i += 2
        elif rest.startswith("tion") and at(i - 1) != "s":
            out += ["s", "j", "ɔ̃"]
            i += 4
        elif c == "c":
            out.append("s" if soft(i) else "k")
            i += 2 if at(i + 1) == "c" and at(i + 2) not in ("e", "i") else 1
        elif c == "ç":
            out.append("s")
            i += 1
        elif c == "g":
            if soft(i):
                out.append("ʐ")
                if at(i + 1) == "e" and at(i + 2) in ("a", "o", "u", "â", "ô"):
                    i += 1  # mangeons: e is silent
            else:
                out.append("ɡ")
            i += 1
        elif c == "s":
            if at(i + 1) == "s":
                out.append("s")
                i += 2
            elif _is_vowel(w, i - 1) and _is_vowel(w, i + 1):
                out.append("z")
                i += 1
            else:
                out.append("s")
                i += 1
        elif c == "x":
            if i > 0 and w[i - 1] == "e" and _is_vowel(w, i + 1):
                out += ["ɡ", "z"]
            else:
                out += ["k", "s"]
            i += 1
        elif c == "h":
            i += 1
        elif c in "bdfjklmnprtvwz":
            sound = {"j": "ʐ", "r": "ʁ"}.get(c, c)
            if not (out and at(i - 1) == c):  # doubled consonant
                out.append(sound)
            i += 1
        else:
            i += 1
    return out


# Elided words written joined (cleanup drops the apostrophe): lhomme, jaime, quune.
_ELISIONS: dict[str, tuple[str, ...]] = {
    "qu": ("k",),
    "l": ("l",),
    "d": ("d",),
    "j": ("ʐ",),
    "m": ("m",),
    "s": ("s",),
    "n": ("n",),
    "t": ("t",),
}


def _elided(word: str) -> tuple[str, str] | None:
    """``lhomme`` → ``("l", "homme")`` when only the rest is a content word of the dictionary."""
    if word in LEXICON:
        return None
    for prefix in _ELISIONS:
        rest = word[len(prefix) :]
        if (
            word.startswith(prefix)
            and len(rest) > 2
            and rest[0] in VOWEL_LETTERS + "h"
            and rest in LEXICON
            and rest not in UNSTRESSED
        ):
            return prefix, rest
    return None


def _stress(sounds: list[str]) -> Phones:
    last = max((k for k, s in enumerate(sounds) if s in _VOWELS and s != "ə"), default=-1)
    if last < 0:
        last = max((k for k, s in enumerate(sounds) if s in _VOWELS), default=-1)
    return [(s, int(k == last)) for k, s in enumerate(sounds)]


def stress(word: str, plural_verb: bool = False) -> str:
    """Word with «+» before the last pronounced vowel group (function words: no «+»)."""
    if word in UNSTRESSED:
        return word
    elided = _elided(word)
    if elided is not None:
        return elided[0] + stress(elided[1])
    if word in LEXICON:
        groups = vowel_groups(word, VOWEL_LETTERS)
        syllable = LEXICON.stressed_syllable(word)
        if syllable < 0 or not groups:
            return word
        return mark(word, groups[min(syllable, len(groups) - 1)])
    core = _core(word, plural_verb)
    groups = [g for g in vowel_groups(core, VOWEL_LETTERS) if g < len(core)]
    if not groups:
        return word
    return mark(word, groups[-1])


def phones(reading: str, plural_verb: bool = False) -> Phones:
    """Word phonemes with stress level: the last full vowel (none for function words)."""
    word = reading.replace("+", "")
    entry = LEXICON.get(word)
    if entry is not None:
        return entry
    elided = _elided(word)
    if elided is not None:
        return [*((phone, 0) for phone in _ELISIONS[elided[0]]), *phones(elided[1])]
    return _stress(_read(word, plural_verb))


def plural_after(previous: str) -> bool:
    """After ils/elles (qu'ils) the verb ending -ent is silent."""
    return previous in _PLURAL_SUBJECTS


LEXICON.default_stress = lambda word, sounds: _stress(sounds)
