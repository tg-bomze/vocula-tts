"""Portuguese (Brazilian standard): letters → phonemes and stress."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..common.lexicon import Lexicon, ipa_table, stress_by_rule
from ..common.rules import Phones, mark

VOWEL_LETTERS = "aeiouáâàãéêíóôõúü"
_ACCENTED = frozenset("áâéêíóôú")
_TILDE = frozenset("ãõ")
_STRONG = frozenset("aeoáâàãéêóôõíú")
_PLAIN = {"á": "a", "â": "a", "à": "a", "é": "e", "ê": "e", "í": "i", "ó": "o", "ô": "o", "ú": "u"}
_VOWELS = frozenset({"a", "e", "i", "o", "u", "ɐ", "ɑ̃", "ɛ̃", "ɔ̃", "ĩ", "ũ"})
_CONSONANT_LETTERS = "bcçdfghjklmnpqrstvwxyz"

LEXICON = Lexicon(
    _VOWELS,
    {
        "o": "u",
        "os": "u s",
        "a": "a",
        "as": "a s",
        "e": "i",
        "é": "ˈe",
        "de": "dʒ i",
        "do": "d u",
        "da": "d a",
        "dos": "d u s",
        "das": "d a s",
        "que": "k i",
        "se": "s i",
        "me": "m i",
        "te": "tʃ i",
        "lhe": "lʲ i",
        "um": "ũ",
        "uma": "ˈu m a",
        "em": "ɛ̃ j",
        "no": "n u",
        "na": "n a",
        "com": "k ɔ̃",
        "por": "p u ɾ",
        "para": "p a ɾ a",
        "mas": "m a s",
        "eu": "ˈe u",
        "você": "v o s ˈe",
        "muito": "m ˈũ j t u",
        "bem": "b ˈɛ̃ j",
        "também": "t ɑ̃ b ˈɛ̃ j",
        "obrigado": "o b ɾ i ɡ ˈa d u",
        "obrigada": "o b ɾ i ɡ ˈa d ɐ",
    },
)
# IPA dictionary (``LEXICON.use(path, ipa=True)``): strong r (ʁ h x χ) — [x], ɛ ɔ — [e o].
# ipa-dict writes the glides as y and ʊ̃/ỹ (nasal): «abaixa» a.bay.ˈʃa, «falam» ˈfa.lãʊ̃,
# «falem» ˈfa.lẽỹ; y is never the vowel [ʏ] there.
LEXICON.ipa = ipa_table(
    {
        "y": ("j",),
        "y\u0303": ("j",),
        "ʊ\u0303": ("w",),
        "ʁ": ("x",),
        "h": ("x",),
        "χ": ("x",),
        "ɣ": ("x",),
        "ɦ": ("x",),
        "r": ("x",),
        "ʊ": ("u",),
        "ɪ": ("i",),
        "ɫ": ("w",),
        "ɐ\u0303": ("ɑ̃",),
    }
)
UNSTRESSED: frozenset[str] = frozenset(
    word for word in LEXICON.entries if LEXICON.stressed_syllable(word) < 0
)


@dataclass(frozen=True)
class Norm:
    """A pronunciation norm read by these rules: ``lexicon`` — its dictionary, ``unstressed`` —
    its unstressed function words, ``european`` — the European differences (``phones``)."""

    lexicon: Lexicon
    unstressed: frozenset[str]
    european: bool = False


# European norm: its vowels (with [ɨ]) and the letters that voice a coda s z before them.
EUROPEAN_VOWELS = _VOWELS | {"ɨ"}
_VOICED_LETTERS = frozenset("bdgjlmnrvz")


# Before these letters u of qu gu is a pronounced [w].
_OPEN = frozenset("aáâãoóôõ")
_X_KS = re.compile(
    r"t[áa]xi(?![mn])|fix|flux|sex(?![tc])|tóxic|toxic|oxig|anex|flex|plex|conex|ortodox|paradox|boxe"
)
_X_S = re.compile(r"pr[oó]xim|m[aá]xim|aux[ií]l|troux|sintax")


def _x(word: str, i: int, european: bool) -> tuple[str, ...]:
    """The letter x: exame [z], texto [s], próximo [s], táxi tórax [ks], otherwise [ʂ]."""
    after = word[i + 1] if i + 1 < len(word) else ""
    if any(match.start() < i < match.end() for match in _X_S.finditer(word)):
        return ("s",)
    if any(match.start() < i < match.end() for match in _X_KS.finditer(word)):
        return ("k", "s")
    if after == "c" and word[i + 2 : i + 3] in tuple("eiéêí") and not european:
        return ()  # excelente: the c is the [s]
    if i and after and after not in VOWEL_LETTERS + "h":
        return ("ʂ",) if european else ("s",)
    if after and word[:i] in ("e", "ê", "ine", "coe", "ree"):
        return ("z",)
    if i and not after and word != "ex" and not (european and word.endswith(("lix", "nix"))):
        return ("k", "s")
    return ("ʂ",)


def _silent_u(word: str, i: int) -> bool:
    if word[i] != "u" or i == 0 or i + 1 >= len(word):
        return False
    return word[i - 1] in "qg" and word[i + 1] in "eiéêí"


def _nuclei(word: str) -> list[list[int]]:
    """Syllable nuclei: adjacent vowels form one nucleus, except two strong ones in a row."""
    groups: list[list[int]] = []
    previous = -2
    for i, char in enumerate(word):
        if char not in VOWEL_LETTERS or _silent_u(word, i):
            continue
        joined = (
            previous == i - 1 and groups and not (word[previous] in _STRONG and char in _STRONG)
        )
        if joined or (previous == i - 1 and word[previous : i + 1] in ("ão", "ãe", "õe")):
            groups[-1].append(i)
        else:
            groups.append([i])
        previous = i
    return groups


def _nasal(word: str, k: int) -> bool:
    """The vowel letter at ``k`` is nasal: m n follow and end the syllable (not nh)."""
    n = len(word)
    after = word[k + 2] if k + 2 < n else ""
    if k + 1 >= n or word[k + 1] not in ("m", "n") or after == "h":
        return False
    return after in ("", "s") or after not in VOWEL_LETTERS


def _glide(word: str, k: int, stress_at: int) -> bool:
    """The letter at ``k`` is i u after a strong vowel and not stressed: a diphthong glide."""
    if not 0 < k < len(word) or k == stress_at or _nasal(word, k):
        return False
    return _PLAIN.get(word[k], word[k]) in "iu" and word[k - 1] in _STRONG


def stress(word: str, norm: Norm | None = None) -> str:
    """Word with «+» by the stress rules (function words: no «+»); ``norm`` — the dictionary
    and function words of another norm (default Brazilian)."""
    lexicon = LEXICON if norm is None else norm.lexicon
    if word in (UNSTRESSED if norm is None else norm.unstressed):
        return word
    nuclei = _nuclei(word)
    if word in lexicon:
        syllable = lexicon.stressed_syllable(word)
        if syllable < 0 or not nuclei:
            return word
        return mark(word, nuclei[min(syllable, len(nuclei) - 1)][0])
    accented = next((i for i, c in enumerate(word) if c in _ACCENTED), None)
    if accented is None:
        accented = next((i for i, c in enumerate(word) if c in _TILDE), None)
    if accented is not None:
        return mark(word, accented)
    if not nuclei:
        return word
    paroxytone = word.endswith(("a", "e", "o", "as", "es", "os", "am", "em", "ens"))
    nucleus = nuclei[-2] if paroxytone and len(nuclei) > 1 else nuclei[-1]
    strong = [i for i in nucleus if word[i] in _STRONG]
    return mark(word, strong[0] if strong else nucleus[0])


def phones(reading: str, norm: Norm | None = None) -> Phones:
    """Word phonemes with stress level («+» in ``reading``); ``norm`` — another norm (default
    Brazilian)."""
    word = reading.replace("+", "")
    entry = (LEXICON if norm is None else norm.lexicon).get(word)
    if entry is not None:
        return entry
    european = norm is not None and norm.european
    vowels = EUROPEAN_VOWELS if european else _VOWELS
    stress_at = reading.find("+")  # position of the stressed letter in word
    out: Phones = []
    n = len(word)
    nuclei = _nuclei(word)
    last_nucleus = nuclei[-1] if nuclei else []
    i = 0

    def at(k: int) -> str:
        return word[k] if 0 <= k < n else ""

    def vowel(k: int) -> bool:
        return at(k) != "" and at(k) in VOWEL_LETTERS

    def add(phone: str, k: int) -> None:
        out.append((phone, int(k == stress_at and phone in vowels)))

    def coda(k: int) -> bool:
        """Position k ends a syllable: a consonant or the end of the word follows."""
        return not vowel(k + 1)

    while i < n:
        c = word[i]
        rest = word[i:]
        unstressed_final = i in last_nucleus and stress_at not in last_nucleus
        if c in VOWEL_LETTERS:
            if _silent_u(word, i):
                i += 1
                continue
            if c == "u" and i and word[i - 1] in "qg" and i != stress_at and at(i + 1) in _OPEN:
                out.append(("w", 0))  # quando, água
                i += 1
                continue
            if c == "ü":  # old spelling: pingüim, agüentar — a pronounced [w]
                out.append(("w", 0))
                i += 1
                continue
            if rest.startswith("ão"):
                add("ɑ̃", i)
                out.append(("w", 0))  # pão [ɑ̃ w]
                i += 2
                continue
            if rest.startswith(("ãe", "õe")):
                add("ɑ̃" if c == "ã" else "ɔ̃", i)
                out.append(("j", 0))
                i += 2
                continue
            if c in _TILDE:
                add("ɑ̃" if c == "ã" else "ɔ̃", i)
                i += 1
                continue
            if _nasal(word, i):
                base = _PLAIN.get(c, c)
                final = i + 2 >= n or word[i + 2 :] == "s"
                if base == "a" and at(i + 1) == "m" and final:
                    add("ɑ̃", i)
                    out.append(("w", 0))  # falam [ɑ̃ w]
                elif base == "e" and final:
                    add("ɑ̃" if european else "ɛ̃", i)
                    out.append(("j", 0))  # bem, homens
                else:
                    add({"a": "ɑ̃", "e": "ɛ̃", "i": "ĩ", "o": "ɔ̃", "u": "ũ"}[base], i)
                i += 2
                continue
            base = _PLAIN.get(c, c)
            if european:
                i = _european_vowel(word, i, stress_at, out, vowels)
                continue
            if unstressed_final and base in "eo" and word[i + 1 :] in ("", "s"):
                base = "i" if base == "e" else "u"
            elif unstressed_final and base == "a" and word[i + 1 :] in ("", "s"):
                base = "ɐ"
            elif base in "iu" and i != stress_at and at(i - 1) and at(i - 1) in _STRONG:
                out.append(("j" if base == "i" else "w", 0))  # diphthong: pai, mau
                i += 1
                continue
            add(base, i)
            i += 1
            continue
        # consonants
        if rest.startswith("ch"):
            out.append(("ʂ", 0))
            i += 2
        elif rest.startswith("lh"):
            out.append(("lʲ", 0))
            i += 2
        elif rest.startswith("nh"):
            out.append(("nʲ", 0))
            i += 2
        elif rest.startswith("rr"):
            out.append(("ʁ" if european else "x", 0))
            i += 2
        elif european and rest.startswith("sc") and at(i + 2) and at(i + 2) in "eiéêí":
            out.extend((("ʂ", 0), ("s", 0)))  # nascer [ʃs]
            i += 2
        elif rest.startswith("ss") or (
            rest.startswith("sc") and at(i + 2) and at(i + 2) in "eiéêí"
        ):
            out.append(("s", 0))
            i += 2
        elif c == "q":
            out.append(("k", 0))
            i += 1
        elif c == "c":
            out.append(("s", 0) if at(i + 1) and at(i + 1) in "eiéêí" else ("k", 0))
            i += 1
        elif c == "ç":
            out.append(("s", 0))
            i += 1
        elif c == "g":
            out.append(("ʐ", 0) if at(i + 1) and at(i + 1) in "eiéêí" else ("ɡ", 0))
            i += 1
        elif c == "j":
            out.append(("ʐ", 0))
            i += 1
        elif c == "x":
            out.extend((phone, 0) for phone in _x(word, i, european))
            i += 1
        elif c == "h":
            i += 1
        elif european and c in "sz" and coda(i):
            out.append(("ʐ", 0) if at(i + 1) in _VOICED_LETTERS else ("ʂ", 0))  # mesmo, luz
            i += 1
        elif c == "s":
            out.append(("z", 0) if vowel(i - 1) and vowel(i + 1) else ("s", 0))
            i += 1
        elif c == "z":
            out.append(("s", 0) if i == n - 1 else ("z", 0))
            i += 1
        elif c == "r":
            initial = i == 0 or at(i - 1) in ("n", "l", "s")
            strong = "ʁ" if european else "x"
            out.append((strong, 0) if initial else ("ɾ", 0))
            i += 1
        elif c == "l":
            vocalized = not european and coda(i) and i > 0 and vowel(i - 1)
            out.append(("w", 0) if vocalized else ("l", 0))
            i += 1
        elif c in _CONSONANT_LETTERS:
            out.append(({"y": "j", "w": "w"}.get(c, c), 0))
            i += 1
        else:
            i += 1
    # t d before [i] — [tʃ dʒ] (Brazilian only)
    for k in range(len(out) - 1):
        if not european and out[k][0] in ("t", "d") and out[k + 1][0] in ("i", "ĩ"):
            out[k] = ("tʃ" if out[k][0] == "t" else "dʒ", 0)
    return out


def _european_vowel(word: str, i: int, stress_at: int, out: Phones, vowels: frozenset[str]) -> int:
    """An oral vowel letter of the European norm at ``i``; returns the next position.

    Unstressed a e o are reduced to [ɐ ɨ u] (word-initial e and e before a vowel — [i]) unless a
    diphthong glide follows; ei — [ɐ j], ou — [o], â — [ɐ]; i u after a strong vowel — [j w].
    """
    c = word[i]
    base = _PLAIN.get(c, c)
    following = word[i + 1] if i + 1 < len(word) else ""
    if base in "iu" and _glide(word, i, stress_at):
        out.append(("j" if base == "i" else "w", 0))
        return i + 1
    glide = _glide(word, i + 1, stress_at)
    if c == "â" or (base == "e" and glide and following == "i"):
        phone = "ɐ"
    elif i == stress_at or c not in "aeo" or glide:
        phone = base
    elif c == "e":
        phone = "i" if i == 0 or (following != "" and following in VOWEL_LETTERS) else "ɨ"
    else:
        phone = "ɐ" if c == "a" else "u"
    out.append((phone, int(i == stress_at and phone in vowels)))
    if base == "o" and glide and following == "u":
        return i + 2  # ou — [o]
    return i + 1


# Transcription without «ˈ» (Wiktionary dictionaries): the stressed syllable follows the rules.
LEXICON.default_stress = stress_by_rule(stress, VOWEL_LETTERS, _VOWELS)
