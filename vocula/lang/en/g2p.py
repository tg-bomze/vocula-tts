"""English (American standard): word → phonemes and stress."""

from __future__ import annotations

from ..common.lexicon import proportional
from ..common.rules import Phones, mark
from . import lexicon
from .lexicon import ARPABET, REDUCED

VOWEL_LETTERS = "aeiouy"
_VOWELS = frozenset({"a", "e", "i", "o", "u", "æ", "ɪ", "ʊ", "ə"})

# --- dictionary and endings (ARPAbet) ---

_SIBILANT = frozenset(("S", "Z", "SH", "ZH", "CH", "JH"))
_VOICELESS = frozenset(("P", "T", "K", "F", "TH"))
_SUFFIXES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ness", ("N", "AH0", "S")),
    ("ment", ("M", "AH0", "N", "T")),
    ("less", ("L", "AH0", "S")),
    ("ful", ("F", "AH0", "L")),
    ("ly", ("L", "IY0")),
    ("est", ("AH0", "S", "T")),
    ("er", ("ER0",)),
)


def _stems(word: str, cut: int) -> list[str]:
    """Stem candidates after cutting ``cut`` letters: as is, with silent e, undoubled, with y."""
    stem = word[:-cut]
    out = [stem, stem + "e"]
    if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiouslz":
        out.append(stem[:-1])
    if stem.endswith("i"):
        out.append(stem[:-1] + "y")
    return [candidate for candidate in out if len(candidate) > 1]


def _join(codes: tuple[str, ...], tail: tuple[str, ...]) -> tuple[str, ...]:
    """Stem + ending; the same consonant at the junction is written once (careful + ly)."""
    if codes and tail and codes[-1] == tail[0] and codes[-1][-1] not in "012":
        tail = tail[1:]
    return (*codes, *tail)


def entry(word: str, depth: int = 0) -> tuple[str, ...] | None:
    """ARPAbet of a word: dictionary, or dictionary stem + ending; ``None`` if not found."""
    found = lexicon.LEXICON.get(word)
    if found is not None or depth > 1 or len(word) < 4:
        return found

    def base(stem: str) -> tuple[str, ...] | None:
        return entry(stem, depth + 1)

    if word.endswith("s") and not word.endswith("ss"):
        for cut in (1, 2) if word.endswith("es") else (1,):
            for stem in _stems(word, cut) if cut == 2 else [word[:-1]]:
                if cut == 2 and stem.endswith("e") and stem != word[:-1]:
                    continue
                codes = base(stem)
                if codes:
                    last = codes[-1].rstrip("012")
                    tail = (
                        ("IH0", "Z")
                        if last in _SIBILANT
                        else ("S",)
                        if last in _VOICELESS
                        else ("Z",)
                    )
                    return (*codes, *tail)
        if word.endswith("ies"):
            codes = base(word[:-3] + "y")
            if codes:
                return (*codes, "Z")
    if word.endswith("ed"):
        for stem in (*_stems(word, 2), word[:-1]):
            codes = base(stem)
            if codes:
                last = codes[-1].rstrip("012")
                tail = (
                    ("IH0", "D")
                    if last in ("T", "D")
                    else ("T",)
                    if last
                    in _VOICELESS
                    | {
                        "S",
                        "SH",
                        "CH",
                    }
                    else ("D",)
                )
                return (*codes, *tail)
    if word.endswith("ing"):
        for stem in _stems(word, 3):
            codes = base(stem)
            if codes:
                return (*codes, "IH0", "NG")
    for suffix, tail in _SUFFIXES:
        if word.endswith(suffix):
            for stem in _stems(word, len(suffix)):
                codes = base(stem)
                if codes:
                    return _join(codes, tail)
    if word.startswith("un"):
        codes = base(word[2:])
        if codes:
            return ("AH0", "N", *codes)
    return None


def _from_entry(codes: tuple[str, ...]) -> Phones:
    """ARPAbet → phonemes; primary stress (1) — level 1 on the first vowel."""
    out: Phones = []
    for code in codes:
        sounds = REDUCED.get(code) or ARPABET.get(code.rstrip("012"), ())
        primary = code.endswith("1")
        for k, sound in enumerate(sounds):
            out.append((sound, int(primary and k == 0 and sound in _VOWELS)))
    return out


# --- vowel groups and rule-based stress ---


def _is_vowel(word: str, i: int) -> bool:
    """The letter is a vowel (y at the start of a word and before a vowel is a consonant)."""
    if not 0 <= i < len(word) or word[i] not in VOWEL_LETTERS:
        return False
    if word[i] == "u" and i > 0 and word[i - 1] == "q":
        return False  # qu is a consonant cluster
    if word[i] == "y":
        return i > 0 and not (i + 1 < len(word) and word[i + 1] in "aeiou")
    return True


def _groups(word: str) -> list[tuple[int, int]]:
    """Groups of vowel letters ``(start, end)``; silent final e (and -es -ed) is not a group,
    a final consonant + le is a group of its own (table)."""
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(word):
        if _is_vowel(word, i):
            j = i
            while _is_vowel(word, j + 1):
                j += 1
            spans.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    if len(spans) > 1:
        last = spans[-1]
        tail = word[last[0] :]
        before = word[: last[0]]
        syllabic_le = tail == "e" and before.endswith("l") and before[-2:-1] not in ("", *"aeiouyl")
        if (
            (tail == "e" and not syllabic_le)
            or (tail == "ed" and not before.endswith(("t", "d")))
            or (tail == "es" and not before.endswith(("s", "x", "z", "ch", "sh", "c", "g")))
        ):
            spans.pop()
    return spans


_UNSTRESSED_SUFFIXES = (
    "ing",
    "ness",
    "ment",
    "less",
    "ful",
    "able",
    "ible",
    "ism",
    "ist",
    "est",
    "ly",
    "ed",
    "er",
    "es",
    "s",
)
_BEFORE = (
    "tion",
    "sion",
    "cian",
    "tial",
    "cial",
    "cious",
    "tious",
    "ious",
    "ial",
    "ian",
    "ics",
    "ic",
)
_ANTE = ("ity", "ety", "ogy", "graphy", "ical", "ify", "ometer", "ology")
_FINAL = ("ee", "eer", "oon", "ese", "ique", "ette", "esque")
_PREFIXES = ("a", "be", "de", "re", "pre", "un", "dis", "ex", "mis")


def _stress_group(word: str) -> int:
    """Index of the stressed vowel group of an unknown word."""
    groups = _groups(word)
    if len(groups) <= 1:
        return 0 if groups else -1

    def index_at(position: int) -> int:
        """Index of the group starting no earlier than ``position``."""
        return next((k for k, (start, _) in enumerate(groups) if start >= position), len(groups))

    for suffix in _FINAL:
        if word.endswith(suffix):
            return len(groups) - 1
    for suffix in _BEFORE:
        if word.endswith(suffix) or word.endswith(suffix + "s"):
            at = index_at(word.rfind(suffix))
            return max(0, at - 1)
    for suffix in _ANTE:
        if word.endswith(suffix) or word.endswith(suffix + "s"):
            at = index_at(word.rfind(suffix))
            return max(0, at - 1)
    stem = word
    for _ in range(2):
        for suffix in _UNSTRESSED_SUFFIXES:
            cut = stem[: -len(suffix)]
            if stem.endswith(suffix) and len(_groups(cut)) >= 1 and len(cut) >= 3:
                if suffix == "s" and stem.endswith(("ss", "us", "is")):
                    continue
                stem = cut
                break
    count = len([g for g in groups if g[0] < len(stem)]) or 1
    if count == 1:
        return 0
    for prefix in _PREFIXES:
        rest = stem[len(prefix) :]
        doubled = rest[:1] == rest[1:2]  # apple, anna — not a prefix
        prefixed = stem.startswith(prefix) and rest[:1] and not _is_vowel(rest, 0)
        if prefixed and count == 2 and not doubled and not stem.endswith("a"):
            return 1
    if count == 2:
        return 0
    penult_start, penult_end = groups[count - 2]
    following = stem[penult_end : groups[count - 1][0]]
    for digraph in ("th", "sh", "ch", "ph", "ck", "ng", "gh", "wh", "qu"):
        following = following.replace(digraph, "x")
    heavy = penult_end - penult_start > 1 or len(following) > 1
    return count - 2 if heavy else count - 3


# --- rule-based reading ---

_LONG = {
    "a": ("e", "ɪ"),
    "e": ("i",),
    "i": ("a", "ɪ"),
    "o": ("o", "ʊ"),
    "u": ("u",),
    "y": ("a", "ɪ"),
}
_SHORT = {"a": ("æ",), "e": ("e",), "i": ("ɪ",), "o": ("a",), "u": ("a",), "y": ("ɪ",)}
_DIGRAPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("eigh", ("e", "ɪ")),
    ("ough", ("o",)),
    ("augh", ("o",)),
    ("igh", ("a", "ɪ")),
    ("ee", ("i",)),
    ("ea", ("i",)),
    ("oo", ("u",)),
    ("ai", ("e", "ɪ")),
    ("ay", ("e", "ɪ")),
    ("ey", ("e", "ɪ")),
    ("oa", ("o", "ʊ")),
    ("ou", ("a", "ʊ")),
    ("ow", ("a", "ʊ")),
    ("oi", ("o", "ɪ")),
    ("oy", ("o", "ɪ")),
    ("au", ("o",)),
    ("aw", ("o",)),
    ("ew", ("u",)),
    ("ue", ("u",)),
    ("ui", ("u",)),
    ("ie", ("i",)),
    ("ei", ("i",)),
    ("eu", ("j", "u")),
)
_CONSONANT_SOUNDS = {
    "b": "b",
    "d": "d",
    "f": "f",
    "h": "h",
    "j": "dʒ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "p": "p",
    "r": "ɹ",
    "t": "t",
    "v": "v",
    "w": "w",
    "z": "z",
}
_VOICED_LETTERS = frozenset("bdglmnrvwaeiouy")


def _read(word: str, target: int) -> list[tuple[str, bool]]:
    """Rule-based phonemes; ``target`` is the stressed group (its first vowel is marked)."""
    groups = _groups(word)
    span = groups[target] if 0 <= target < len(groups) else (-1, -1)
    starts = {start for start, _ in groups}
    out: list[tuple[str, bool]] = []
    n = len(word)
    marked = False

    def at(k: int) -> str:
        return word[k] if 0 <= k < n else ""

    def add(sounds: tuple[str, ...], stressed: bool = False) -> None:
        nonlocal marked
        for sound in sounds:
            flag = stressed and not marked and sound in _VOWELS
            marked = marked or flag
            out.append((sound, flag))

    def in_group(k: int) -> bool:
        return any(start <= k < end for start, end in groups)

    i = 0
    while i < n:
        c = word[i]
        rest = word[i:]
        stressed = span[0] <= i < span[1]
        # --- suffixes and consonant clusters ---
        if rest in ("tion", "tions", "cian", "cians"):
            add(("ʂ", "ə", "n"))
            add(("z",) if rest.endswith("s") else ())
            break
        if rest in ("sion", "sions"):
            add(("ʐ" if _is_vowel(word, i - 1) else "ʂ", "ə", "n"))
            add(("z",) if rest.endswith("s") else ())
            break
        if rest in ("ture", "tures", "sure", "sures"):
            add(("tʃ" if c == "t" else "ʐ" if _is_vowel(word, i - 1) else "ʂ", "ə", "ɹ"))
            add(("z",) if rest.endswith("s") else ())
            break
        if rest in ("tial", "cial", "cious", "tious"):
            add(("ʂ", "ə", "l" if rest.endswith("al") else "s"))
            break
        if rest in ("ous",) and not stressed:
            add(("ə", "s"))
            break
        if rest in ("le", "les") and i > 0 and not _is_vowel(word, i - 1) and at(i - 1) != "l":
            add(("ə", "l"))
            add(("z",) if rest.endswith("s") else ())
            break
        # --- vowels ---
        if in_group(i) or (c in VOWEL_LETTERS and _is_vowel(word, i)):
            digraph = next(((g, s) for g, s in _DIGRAPHS if rest.startswith(g)), None)
            if digraph is not None and not (digraph[0] == "ue" and i == n - 2 and at(i - 1) == "q"):
                letters, sounds = digraph
                if letters == "ow" and (i + 2 == n or at(i + 2) not in "n"):
                    sounds = (
                        ("o", "ʊ") if i + 2 == n and at(i - 1) not in ("h", "n", "c") else sounds
                    )
                if letters == "oo" and at(i + 2) == "k":
                    sounds = ("ʊ",)
                if letters == "ie" and i + 2 == n and len(groups) == 1:
                    sounds = ("a", "ɪ")
                if letters == "ey" and i + 2 == n and not stressed:
                    sounds = ("i",)
                if letters == "ea" and at(i + 2) == "d" and i + 3 == n:
                    sounds = ("e",)
                if letters == "ou" and not stressed:
                    sounds = ("ə",)
                add(sounds, stressed or i in starts and stressed)
                i += len(letters)
                continue
            if c == "e" and i == n - 1 and len(groups) and i >= groups[-1][1]:
                i += 1  # silent final e
                continue
            if c == "e" and rest == "ed" and i >= (groups[-1][1] if groups else 0):
                before = word[:i]
                voiceless = before.endswith(("p", "k", "s", "x", "f", "ch", "sh", "ck"))
                add(("t",) if voiceless else ("d",))
                break
            if c == "e" and rest == "es" and i >= (groups[-1][1] if groups else 0):
                i += 1
                continue
            if not stressed and i not in range(*span):
                if c == "y" and i == n - 1:
                    add(("i",))
                elif c in "iy" or (c == "e" and i == 0):
                    add(("ɪ",))
                elif c == "o" and i == n - 1:
                    add(("o", "ʊ"))
                elif c == "e" and i == n - 1:
                    add(("i",))
                elif at(i + 1) == "r" and not _is_vowel(word, i + 2):
                    add(("ə", "ɹ"))
                    i += 2
                    continue
                else:
                    add(("ə",))
                i += 1
                continue
            # stressed single vowel
            nxt = at(i + 1)
            if nxt == "r" and not _is_vowel(word, i + 2) and at(i + 2) != "r":
                sound = {"a": ("a", "ɹ"), "o": ("o", "ɹ")}.get(c, ("ə", "ɹ"))
                add(sound, True)
                i += 2
                continue
            if c == "a" and (rest.startswith(("all", "alk", "alt")) or at(i - 1) == "w"):
                add(("o",) if rest.startswith(("all", "alk", "alt")) else ("a",), True)
                i += 1
                continue
            tail = word[i + 1 :]
            single = len(tail) >= 2 and not _is_vowel(word, i + 1) and _is_vowel(word, i + 2)
            magic = single and word[i + 2 :] in ("e", "es", "ed", "er", "ers", "y")
            magic = magic and word[i + 2 :] != "er" or (single and tail[1:] == "e")
            # long in an open penultimate syllable (paper, music); short in the antepenultimate
            # (quality, family)
            open_long = single and c in "aou" and target == len(groups) - 2 and not magic
            final_open = i == n - 1 or (tail in ("",) and len(groups) == 1)
            cluster_long = (c == "i" and tail[:2] in ("nd", "ld", "gn")) or (
                c == "o" and tail[:2] in ("ld", "lt") and len(groups) == 1
            )
            if c == "u" and at(i - 1) in ("p", "b", "f") and tail[:2] in ("ll", "sh", "t"):
                sound = ("ʊ",)
            elif magic or open_long or final_open or cluster_long:
                sound = _LONG.get(c, ("a",))
                if c == "u" and at(i - 1) not in ("", "r", "l", "j", "s", "h", "t", "d", "n", "z"):
                    sound = ("j", "u")  # cute, music; rule, tube — [u]
            else:
                sound = _SHORT.get(c, ("a",))
            add(sound, True)
            i += 1
            continue
        # --- consonants ---
        if i == 0 and rest[:2] in ("kn", "wr", "gn", "ps"):
            add(({"kn": "n", "wr": "ɹ", "gn": "n", "ps": "s"}[rest[:2]],))
            i += 2
            continue
        if rest.startswith("tch"):
            add(("tʃ",))
            i += 3
        elif rest.startswith("dge"):
            add(("dʒ",))
            i += 2
        elif rest.startswith("ch"):
            add(("k",) if at(i + 2) in ("r", "l") else ("tʃ",))
            i += 2
        elif rest.startswith("sh"):
            add(("ʂ",))
            i += 2
        elif rest.startswith("th"):
            add(("ð",) if word[i + 2 : i + 4] == "er" and i > 0 else ("θ",))
            i += 2
        elif rest.startswith("ph"):
            add(("f",))
            i += 2
        elif rest.startswith("gh"):
            add(("ɡ",) if i == 0 else ())
            i += 2
        elif rest.startswith("ng") and at(i + 2) in ("e", "i", "y") and at(i + 3):
            add(("n", "dʒ"))  # engine, danger
            i += 2
        elif rest.startswith("ng"):
            add(("ŋ",))
            i += 2
        elif rest.startswith("nk"):
            add(("ŋ", "k"))
            i += 2
        elif rest.startswith("ck"):
            add(("k",))
            i += 2
        elif rest.startswith("wh"):
            add(("h",) if at(i + 2) == "o" else ("w",))
            i += 2
        elif rest.startswith("qu"):
            add(("k", "w"))
            i += 2
        elif rest == "mb":
            add(("m",))
            i += 2
        elif c == "c":
            soft = at(i + 1) in ("e", "i", "y")
            if at(i + 1) == "c":
                add(("k",))
                i += 1
                continue
            add(("s",) if soft else ("k",))
            i += 1
        elif c == "g":
            soft = at(i + 1) in ("e", "i", "y") and i + 1 < n - 1 and at(i - 1) != "g"
            add(("dʒ",) if soft else ("ɡ",))
            i += 2 if at(i + 1) == "g" else 1
        elif c == "x":
            add(("z",) if i == 0 else ("k", "s"))
            i += 1
        elif c == "s":
            if at(i + 1) == "s":
                add(("s",))
                i += 2
                continue
            between = _is_vowel(word, i - 1) and _is_vowel(word, i + 1) and i + 1 < n - 1
            final = i == n - 1 and i > 0 and at(i - 1) in _VOICED_LETTERS and at(i - 1) not in "u"
            add(("z",) if between or final else ("s",))
            i += 1
        elif c == "y":
            add(("j",))
            i += 1
        elif c in _CONSONANT_SOUNDS:
            if not (i > 0 and word[i - 1] == c):  # doubled consonant
                add((_CONSONANT_SOUNDS[c],))
            i += 1
        else:
            i += 1
    return out


# --- language interface ---


def _entry_group(word: str, codes: tuple[str, ...]) -> int:
    """Stressed vowel group of a dictionary word (syllables mapped to groups by word fraction)."""
    groups = _groups(word)
    syllables = [code[-1] for code in codes if code[-1] in "012"]
    if "1" not in syllables or not groups:
        return -1
    syllable = syllables.index("1")
    if len(syllables) != len(groups):
        syllable = proportional(syllable, len(syllables), len(groups))  # nineteen
    return syllable


def stress(word: str) -> str:
    """Word with «+» before the stressed vowel group (function words from the dictionary: none)."""
    codes = entry(word)
    group = _entry_group(word, codes) if codes is not None else _stress_group(word)
    groups = _groups(word)
    if group < 0 or not groups:
        return word
    return mark(word, groups[group][0])


def phones(reading: str) -> Phones:
    """Word phonemes with stress level («+» in ``reading``; dictionary stress for known words)."""
    word = reading.replace("+", "")
    codes = entry(word)
    if codes is not None:
        return _from_entry(codes)
    groups = _groups(word)
    plus = reading.find("+")
    if plus >= 0:
        target = next((k for k, (start, end) in enumerate(groups) if start <= plus < end), -1)
        if target < 0:
            target = next((k for k, (start, _) in enumerate(groups) if start >= plus), -1)
    else:
        target = _stress_group(word)
    sounds = _read(word, target)
    return [(sound, int(flag and plus >= 0)) for sound, flag in sounds]
