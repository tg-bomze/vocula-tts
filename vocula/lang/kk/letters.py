"""Kazakh alphabet, vowel classes, homoglyph folding and the 2021 Latin alphabet."""

from __future__ import annotations

import re
import unicodedata

# Kazakh-only letters (absent from Russian), lower and upper case.
KK_ONLY_LOWER = "әғқңөұүһі"
KK_ONLY_UPPER = "ӘҒҚҢӨҰҮҺІ"
KK_ONLY = KK_ONLY_LOWER + KK_ONLY_UPPER
# Content of a regex character class with every Cyrillic letter a Kazakh text may contain
# (the 42-letter Kazakh alphabet plus the Russian-only ъ ь ё щ э found in loans).
LETTERS = "а-яёА-ЯЁ" + KK_ONLY

# Native vowel letters by row (palatal harmony). у and и are glide-vowels and stay out of
# both rows; э ю я ё appear only in loans.
BACK_VOWELS = "аоұы"
FRONT_VOWELS = "әеөүі"
LOAN_VOWELS = "эюяё"
GLIDE_VOWELS = "уи"
VOWELS = BACK_VOWELS + FRONT_VOWELS + GLIDE_VOWELS + LOAN_VOWELS
VOWEL_SET: frozenset[str] = frozenset(VOWELS + VOWELS.upper())

# Unambiguous look-alikes of Kazakh letters: IPA letters and Cyrillic letters of other
# alphabets typed instead of ә ө ү ұ қ ғ ң һ і. Applied everywhere.
HOMOGLYPHS: dict[str, str] = {
    "ə": "ә",  # ə LATIN SMALL LETTER SCHWA
    "ǝ": "ә",  # ǝ LATIN SMALL LETTER TURNED E
    "Ə": "Ә",  # Ə LATIN CAPITAL LETTER SCHWA
    "Ǝ": "Ә",  # Ǝ LATIN CAPITAL LETTER REVERSED E
    "ӛ": "ә",  # ӛ CYRILLIC SMALL LETTER SCHWA WITH DIAERESIS
    "Ӛ": "Ә",
    "ɵ": "ө",  # ɵ LATIN SMALL LETTER BARRED O
    "Ɵ": "Ө",  # Ɵ LATIN CAPITAL LETTER O WITH MIDDLE TILDE
    "ѳ": "ө",  # ѳ CYRILLIC SMALL LETTER FITA
    "Ѳ": "Ө",
    "ӫ": "ө",  # ӫ CYRILLIC SMALL LETTER BARRED O WITH DIAERESIS
    "Ӫ": "Ө",
    "ҟ": "қ",  # ҟ CYRILLIC SMALL LETTER KA WITH STROKE
    "Ҟ": "Қ",
    "ӄ": "қ",  # ӄ CYRILLIC SMALL LETTER KA WITH HOOK
    "Ӄ": "Қ",
    "ҝ": "қ",  # ҝ CYRILLIC SMALL LETTER KA WITH VERTICAL STROKE
    "Ҝ": "Қ",
    "ғ": "ғ",  # (already ғ; kept for completeness of the table)
    "ҕ": "ғ",  # ҕ CYRILLIC SMALL LETTER GHE WITH MIDDLE HOOK
    "Ҕ": "Ғ",
    "ӻ": "ғ",  # ӻ CYRILLIC SMALL LETTER GHE WITH STROKE AND HOOK
    "Ӻ": "Ғ",
    "ӊ": "ң",  # ӊ CYRILLIC SMALL LETTER EN WITH TAIL
    "Ӊ": "Ң",
    "ӈ": "ң",  # ӈ CYRILLIC SMALL LETTER EN WITH HOOK
    "Ӈ": "Ң",
    "ҥ": "ң",  # ҥ CYRILLIC SMALL LIGATURE EN GHE
    "Ҥ": "Ң",
    "ї": "і",  # ї Ukrainian yi (dots lost in Kazakh fonts)
    "Ї": "І",
    "ӏ": "і",  # ӏ CYRILLIC SMALL LETTER PALOCHKA
    "Ӏ": "І",  # Ӏ CYRILLIC LETTER PALOCHKA
    "ӱ": "ү",  # ӱ CYRILLIC SMALL LETTER U WITH DIAERESIS (Altai/Mari ü)
    "Ӱ": "Ү",
    "ў": "ұ",  # ў Belarusian short u, sometimes typed for ұ
    "Ў": "Ұ",
}
_HOMOGLYPH_TABLE = str.maketrans(HOMOGLYPHS)

# Latin look-alikes typed inside Cyrillic words (kaznlp ScriptFixer-style facts, own table).
# Only applied to tokens that already contain Cyrillic letters: a Latin ``i`` in ``бiр`` is
# і, a Latin ``h`` in ``жиhаз`` is һ.
LATIN_IN_CYRILLIC: dict[str, str] = {
    "a": "а",
    "c": "с",
    "e": "е",
    "o": "о",
    "p": "р",
    "x": "х",
    "y": "у",
    "i": "і",
    "h": "һ",
    "k": "к",
    "A": "А",
    "B": "В",
    "C": "С",
    "E": "Е",
    "H": "Н",
    "K": "К",
    "M": "М",
    "O": "О",
    "P": "Р",
    "T": "Т",
    "X": "Х",
    "Y": "Ү",
    "I": "І",
}
_LATIN_IN_CYRILLIC_TABLE = str.maketrans(LATIN_IN_CYRILLIC)
_MIXED = re.compile(rf"[{LETTERS}A-Za-z\u0300-\u036f+]+")
_CYRILLIC = re.compile(rf"[{LETTERS}]")
_LATIN = re.compile(r"[A-Za-z]")


def fold_homoglyphs(text: str) -> str:
    """Replace look-alike characters typed instead of Kazakh letters.

    NFC first, then unambiguous IPA/other-Cyrillic look-alikes everywhere, then Latin
    look-alikes only inside tokens that mix Latin and Cyrillic letters (``бiр`` -> ``бір``).
    Pure Latin words are left alone.
    """
    text = unicodedata.normalize("NFC", text).translate(_HOMOGLYPH_TABLE)

    def fix(match: re.Match[str]) -> str:
        token = match[0]
        if _CYRILLIC.search(token) and _LATIN.search(token):
            return token.translate(_LATIN_IN_CYRILLIC_TABLE)
        return token

    return _MIXED.sub(fix, text)


# --- Latin-2021 -> Cyrillic -------------------------------------------------------------

# Letters that exist only in the Kazakh Latin alphabet (never in English).
LATIN_KK_MARKERS = "äöüğşūñıİÄÖÜĞŞŪÑ"
_LATIN_VOWELS = frozenset("aäeıioöuūüy")
_LATIN_SINGLE: dict[str, str] = {
    "a": "а",
    "ä": "ә",
    "b": "б",
    "v": "в",
    "g": "г",
    "ğ": "ғ",
    "d": "д",
    "e": "е",
    "j": "ж",
    "z": "з",
    "k": "к",
    "q": "қ",
    "l": "л",
    "m": "м",
    "n": "н",
    "ñ": "ң",
    "o": "о",
    "ö": "ө",
    "p": "п",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "ū": "ұ",
    "ü": "ү",
    "f": "ф",
    "h": "х",
    "ş": "ш",
    "y": "ы",
    "ı": "і",
    "c": "с",
    "w": "у",
    "x": "кс",
}
_IOTATED = {"a": "я", "u": "ю", "o": "ё"}
# Arabic/Persian loans spelt with һ (``h`` is ambiguous between х and һ; х by default).
H_WORDS: dict[str, str] = {
    "gauhar": "гауһар",
    "jihaz": "жиһаз",
    "şahar": "шаһар",
    "qaharman": "қаһарман",
    "aidahar": "айдаһар",
    "kähar": "кәһар",
    "qahar": "қаһар",
    "şähar": "шәһар",
    "tauhid": "тауһид",
}
_LATIN_WORD = re.compile(r"[A-Za-zÀ-ɏİı]+")


def _latin_word(word: str) -> str:
    lower = word.replace("İ", "i").replace("I", "ı").lower()
    if lower in H_WORDS:
        out = H_WORDS[lower]
    else:
        chars: list[str] = []
        i = 0
        while i < len(lower):
            ch = lower[i]
            prev_vowel = i > 0 and lower[i - 1] in _LATIN_VOWELS
            nxt = lower[i + 1] if i + 1 < len(lower) else ""
            if lower.startswith("ştş", i):
                chars.append("щ")
                i += 3
                continue
            if lower.startswith("tş", i):
                chars.append("ч")
                i += 2
                continue
            if lower.startswith("ts", i) and i == 0:  # word-initial ts = ц (цирк)
                chars.append("ц")
                i += 2
                continue
            if ch == "i":
                if nxt in _IOTATED and (i == 0 or prev_vowel):
                    chars.append(_IOTATED[nxt])  # word-initially / after a vowel: я ю ё
                    i += 2
                    continue
                if prev_vowel and nxt not in _LATIN_VOWELS:
                    chars.append("й")  # after a vowel before a consonant/end: й
                else:
                    chars.append("и")
                i += 1
                continue
            chars.append(_LATIN_SINGLE.get(ch, ch))
            i += 1
        out = "".join(chars)
    if word[:1].isupper():
        out = out[:1].upper() + out[1:]
        if len(word) > 1 and word.isupper():
            out = out.upper()
    return out


def latin_to_cyrillic(text: str) -> str:
    """Convert Kazakh Latin-2021 text to Cyrillic, word by word.

    Ambiguities are resolved by defaults: ``i`` is й after a vowel
    before a consonant or word end, else и; ``ia/iu/io`` are я/ю/ё word-initially and after a
    vowel, else и + vowel; ``h`` is х except for a short list of һ-loans; ``ts`` is ц only
    word-initially (т+с at morpheme junctions otherwise); ``I``/``ı`` is і. Non-letters are
    kept. Call only on text already known to be Kazakh Latin (see ``is_kk_latin``).
    """
    text = unicodedata.normalize("NFC", text)
    return _LATIN_WORD.sub(lambda m: _latin_word(m[0]), text)


# Frequent Kazakh words in Latin-2021 spelling (they decide a sentence is Kazakh Latin).
KK_LATIN_WORDS: frozenset[str] = frozenset(
    (
        "men sen ol biz siz olar bul osy sol jäne bar joq emes üşin qazaq qazaqstan da de ta te "
        "ma me ba be pa pe degen dep bolyp boldy edi eken birge kerek keledi bolady jyl jyly"
    ).split()
)


def is_kk_latin(word: str) -> bool:
    """Strong evidence that a Latin word is Kazakh Latin-2021, not English."""
    if any(ch in LATIN_KK_MARKERS for ch in word):
        return True
    lower = word.lower()
    return bool(re.search(r"q(?!u)", lower))
