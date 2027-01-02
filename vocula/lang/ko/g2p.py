"""Korean: Hangul jamo → phonemes (Standard Korean Pronunciation Law, 표준 발음법)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from ..common.lexicon import Lexicon
from ..common.rules import Phones
from .phonology import CHOSEONG, JONGSEONG, JUNGSEONG

VOWEL_LETTERS = JUNGSEONG

_VOWELS: frozenset[str] = frozenset(
    {
        *("a", "e", "ʌ", "o", "u", "ɨ", "i"),
        *("ja", "je", "jʌ", "jo", "ju", "wa", "we", "wʌ", "wi", "ɰi"),
    }
)

# Optional user/external pronunciation dictionary (`VOCULA_DICTIONARIES=ko=path`).
LEXICON = Lexicon(_VOWELS)

# Initial jamo (choseong 0..18): ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ
_INITIAL_PHONEME: tuple[str | None, ...] = (
    "ɡ",
    "k͈",
    "n",
    "d",
    "t͈",
    "ɾ",
    "m",
    "b",
    "p͈",
    "s",
    "s͈",
    None,  # silent ㅇ
    "dʑ",
    "tɕ͈",
    "tɕʰ",
    "kʰ",
    "tʰ",
    "pʰ",
    "h",
)

# Medial jamo (jungseong 0..20): ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ
_MEDIAL_PHONEME: tuple[str, ...] = (
    "a",
    "e",
    "ja",
    "je",
    "ʌ",
    "e",
    "jʌ",
    "je",
    "o",
    "wa",
    "we",
    "we",
    "jo",
    "u",
    "wʌ",
    "we",
    "wi",
    "ju",
    "ɨ",
    "ɰi",
    "i",
)

# Final jamo indices (0 = no final, 1..27 = ᆨ..ᇂ).
_F_NONE = 0
_F_G, _F_KK, _F_GS = 1, 2, 3
_F_N, _F_NJ, _F_NH = 4, 5, 6
_F_D, _F_R = 7, 8
_F_RG, _F_RM, _F_RB = 9, 10, 11
_F_RS, _F_RT, _F_RP, _F_RH = 12, 13, 14, 15
_F_M, _F_B, _F_BS = 16, 17, 18
_F_S, _F_SS, _F_NG = 19, 20, 21
_F_J, _F_CH, _F_K, _F_T, _F_P, _F_H = 22, 23, 24, 25, 26, 27

_I_G, _I_N, _I_D, _I_R, _I_M, _I_B = 0, 2, 3, 5, 6, 7
_I_S, _I_NG, _I_J, _I_H = 9, 11, 12, 18

_DOUBLE_FINAL: dict[int, tuple[int, int]] = {
    _F_GS: (_F_G, _F_S),
    _F_NJ: (_F_N, _F_J),
    _F_NH: (_F_N, _F_H),
    _F_RG: (_F_R, _F_G),
    _F_RM: (_F_R, _F_M),
    _F_RB: (_F_R, _F_B),
    _F_RS: (_F_R, _F_S),
    _F_RT: (_F_R, _F_T),
    _F_RP: (_F_R, _F_P),
    _F_RH: (_F_R, _F_H),
    _F_BS: (_F_B, _F_S),
}

# Double-final simplification (겹받침 단순화): ㄺ/ㄻ/ㄿ keep the second consonant, others the first.
_DOUBLE_SIMPLIFY: dict[int, int] = {
    _F_GS: _F_G,
    _F_NJ: _F_N,
    _F_NH: _F_N,
    _F_RG: _F_G,
    _F_RM: _F_M,
    _F_RB: _F_R,
    _F_RS: _F_R,
    _F_RT: _F_R,
    _F_RP: _F_B,
    _F_RH: _F_R,
    _F_BS: _F_B,
}

# Neutralized 7 representative finals (받침 대표음: ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅇ).
_FINAL_PHONEME: dict[int, str] = {
    _F_G: "k̚",
    _F_KK: "k̚",
    _F_K: "k̚",
    _F_N: "n",
    _F_D: "t̚",
    _F_S: "t̚",
    _F_SS: "t̚",
    _F_J: "t̚",
    _F_CH: "t̚",
    _F_T: "t̚",
    _F_H: "t̚",
    _F_R: "l",
    _F_M: "m",
    _F_B: "p̚",
    _F_P: "p̚",
    _F_NG: "ŋ",
}

_FINAL_TO_INITIAL: dict[int, str] = {
    _F_G: "ɡ",
    _F_KK: "k͈",
    _F_N: "n",
    _F_D: "d",
    _F_R: "ɾ",
    _F_M: "m",
    _F_B: "b",
    _F_S: "s",
    _F_SS: "s͈",
    _F_J: "dʑ",
    _F_CH: "tɕʰ",
    _F_K: "kʰ",
    _F_T: "tʰ",
    _F_P: "pʰ",
}

_NASALIZED: dict[int, str] = {
    **dict.fromkeys((_F_G, _F_KK, _F_K, _F_GS, _F_RG), "ŋ"),
    **dict.fromkeys((_F_D, _F_S, _F_SS, _F_J, _F_CH, _F_T), "n"),
    **dict.fromkeys((_F_B, _F_P, _F_RP, _F_BS), "m"),
}

_TENSIFYING_FINALS: frozenset[int] = frozenset(
    {
        *(_F_G, _F_KK, _F_K, _F_D, _F_S, _F_SS, _F_J, _F_CH, _F_T, _F_B, _F_P),
        *(_F_GS, _F_NJ, _F_RG, _F_RM, _F_RB, _F_RS, _F_RT, _F_RP, _F_BS),
    }
)
_TENSE_OF: dict[str, str] = {"ɡ": "k͈", "d": "t͈", "b": "p͈", "s": "s͈", "dʑ": "tɕ͈"}
_TENSIFIABLE_INITIALS: frozenset[int] = frozenset({_I_G, _I_D, _I_B, _I_S, _I_J})

# Medials triggering ㄷ/ㅌ palatalization (ㅑ ㅕ ㅛ ㅠ ㅣ) and ㅅ alveolo-palatal [ɕ].
_PALATAL_MEDIALS: frozenset[int] = frozenset({2, 6, 12, 17, 20})
_SIBILANT_PALATAL_MEDIALS: frozenset[int] = frozenset({2, 3, 6, 7, 12, 16, 17, 20})

# Lexical exceptions to ㄺ/ㄼ simplification (표준 발음법 제10–11항).
_RG_R_STEMS: frozenset[str] = frozenset("읽맑묽늙굵")  # keep ㄹ before ㄱ: 읽고 → 일꼬
_RB_B_STEMS: frozenset[str] = frozenset("밟")  # 밟다 → 밥따, 밟고 → 밥꼬
_RB_B_PREFIXES: tuple[str, ...] = ("넓죽", "넓둥", "넓적")

# Surface lexical replacements for common ㄴ-insertion compounds before syllable rules.
_WORD_FIXES: tuple[tuple[str, str], ...] = (
    ("십육", "심뉵"),
    ("꽃잎", "꼰닙"),
    ("깻잎", "깬닙"),
    ("나뭇잎", "나문닙"),
    ("뒷일", "뒨닐"),
)

_CHOSEONG_INDEX = {ch: i for i, ch in enumerate(CHOSEONG)}
_JUNGSEONG_INDEX = {ch: i for i, ch in enumerate(JUNGSEONG)}
_JONGSEONG_INDEX = {ch: i + 1 for i, ch in enumerate(JONGSEONG)}


@dataclass
class _Syllable:
    char: str
    initial: int
    medial: int
    final: int
    stressed: bool = False
    initial_phoneme: str | None = None
    final_phoneme: str | None = None


def stress(word: str) -> str:
    """Korean has no lexical word stress; explicit ``+`` marks in the text are honoured."""
    return word


def _compose_char(initial: int, medial: int, final: int) -> str:
    return chr(0xAC00 + (initial * 21 + medial) * 28 + final)


def _parse_syllables(reading: str) -> list[_Syllable]:
    """Parse an NFD Hangul reading (with optional ``+`` before a jungseong vowel) into syllables."""
    out: list[_Syllable] = []
    i = 0
    n = len(reading)
    while i < n:
        ch = reading[i]
        if ch == "+":
            i += 1
            continue
        if ch in _CHOSEONG_INDEX:
            ini = _CHOSEONG_INDEX[ch]
            i += 1
        elif ch in _JUNGSEONG_INDEX:
            ini = _I_NG
        else:
            i += 1
            continue
        marked = False
        if i < n and reading[i] == "+":
            marked = True
            i += 1
        if i >= n or reading[i] not in _JUNGSEONG_INDEX:
            continue
        med = _JUNGSEONG_INDEX[reading[i]]
        i += 1
        fin = _F_NONE
        if i < n and reading[i] in _JONGSEONG_INDEX:
            fin = _JONGSEONG_INDEX[reading[i]]
            i += 1
        out.append(_Syllable(_compose_char(ini, med, fin), ini, med, fin, stressed=marked))
    return out


def _initial_of(syl: _Syllable) -> str | None:
    if syl.initial_phoneme is not None:
        return syl.initial_phoneme or None
    return _INITIAL_PHONEME[syl.initial]


def _final_of(syl: _Syllable, word_nfc: str, pos: int) -> str | None:
    if syl.final_phoneme is not None:
        return syl.final_phoneme or None
    if syl.final == _F_NONE:
        return None
    if syl.final == _F_RB and (
        syl.char in _RB_B_STEMS
        or any(word_nfc.startswith(prefix, pos) for prefix in _RB_B_PREFIXES)
    ):
        return "p̚"
    simplified = _DOUBLE_SIMPLIFY.get(syl.final, syl.final)
    return _FINAL_PHONEME[simplified]


def _palatalized(final: int, medial: int) -> str | None:
    if medial not in _PALATAL_MEDIALS:
        return None
    if final == _F_D:
        return "dʑ"
    if final == _F_T:
        return "tɕʰ"
    return None


def _aspirated(final: int, next_medial: int) -> str | None:
    if final in (_F_G, _F_KK, _F_K):
        return "kʰ"
    if final in (_F_B, _F_P):
        return "pʰ"
    if final in (_F_J, _F_CH):
        return "tɕʰ"
    if final in (_F_D, _F_T):
        return "tɕʰ" if next_medial in _PALATAL_MEDIALS else "tʰ"
    if final in (_F_S, _F_SS):
        return "tʰ"
    return None


def _apply_pair(cur: _Syllable, nxt: _Syllable, word_nfc: str, pos: int) -> None:
    fin, ini = cur.final, nxt.initial
    if fin == _F_NONE:
        return

    # 1. Next syllable starts with silent ㅇ: liaison, palatalization, or ㅎ deletion.
    if ini == _I_NG:
        if fin == _F_NG:
            return
        if fin == _F_H:
            cur.final = _F_NONE
            return
        if fin in _DOUBLE_FINAL:
            first, second = _DOUBLE_FINAL[fin]
            if second == _F_H:
                cur.final = _F_NONE
                nxt.initial_phoneme = _FINAL_TO_INITIAL[first]
                return
            cur.final = first
            moved = _palatalized(second, nxt.medial) or _FINAL_TO_INITIAL[second]
            if first in (_F_G, _F_B) and moved in _TENSE_OF:
                moved = _TENSE_OF[moved]
            nxt.initial_phoneme = moved
            return
        nxt.initial_phoneme = _palatalized(fin, nxt.medial) or _FINAL_TO_INITIAL[fin]
        cur.final = _F_NONE
        return

    # 2. Obstruent coda + ㅎ initial → aspirated onset.
    if ini == _I_H:
        if fin in _DOUBLE_FINAL:
            first, second = _DOUBLE_FINAL[fin]
            asp = _aspirated(second, nxt.medial)
            if asp is not None:
                cur.final = first
                nxt.initial_phoneme = asp
            return
        asp = _aspirated(fin, nxt.medial)
        if asp is not None:
            cur.final = _F_NONE
            nxt.initial_phoneme = asp
        return

    # 3. Coda ㅎ / ㄶ / ㅀ before a consonant.
    if fin in (_F_H, _F_NH, _F_RH):
        survivor = _F_NONE if fin == _F_H else _DOUBLE_FINAL[fin][0]
        if ini in (_I_G, _I_D, _I_B, _I_J):
            cur.final = survivor
            base = _INITIAL_PHONEME[ini]
            assert base is not None
            nxt.initial_phoneme = {"ɡ": "kʰ", "d": "tʰ", "b": "pʰ", "dʑ": "tɕʰ"}[base]
        elif ini == _I_S:
            cur.final = survivor
            nxt.initial_phoneme = "s͈"
        elif ini in (_I_N, _I_M, _I_R):
            cur.final = _F_N if fin == _F_H else survivor
            if cur.final == _F_R and ini in (_I_N, _I_R):
                nxt.initial_phoneme = "ɾ"
            elif ini == _I_R:
                nxt.initial_phoneme = "n"
        return

    # 4. Nasalization & liquidization (비음화 / 유음화).
    is_rb_b = fin == _F_RB and (
        cur.char in _RB_B_STEMS
        or any(word_nfc.startswith(prefix, pos) for prefix in _RB_B_PREFIXES)
    )
    if ini in (_I_N, _I_M):
        if is_rb_b:
            cur.final_phoneme = "m"
            return
        if fin in _NASALIZED:
            cur.final_phoneme = _NASALIZED[fin]
            return
        if ini == _I_N and _final_of(cur, word_nfc, pos) == "l":
            nxt.initial_phoneme = "ɾ"
            return
    elif ini == _I_R:
        if is_rb_b:
            cur.final_phoneme = "m"
            nxt.initial_phoneme = "n"
            return
        if fin in _NASALIZED:
            cur.final_phoneme = _NASALIZED[fin]
            nxt.initial_phoneme = "n"
            return
        simplified = _DOUBLE_SIMPLIFY.get(fin, fin)
        if simplified == _F_N:
            cur.final_phoneme = "l"
            nxt.initial_phoneme = "ɾ"
            return
        if simplified in (_F_M, _F_NG):
            nxt.initial_phoneme = "n"
            return
        if simplified == _F_R:
            return

    # 5. Post-obstruent tensification (경음화).
    if ini in _TENSIFIABLE_INITIALS and fin in _TENSIFYING_FINALS:
        if fin == _F_RG and cur.char in _RG_R_STEMS and ini == _I_G:
            cur.final_phoneme = "l"
        base = _INITIAL_PHONEME[ini]
        assert base is not None
        nxt.initial_phoneme = _TENSE_OF[base]


def _emit_syllable(out: Phones, syl: _Syllable, word_nfc: str, pos: int) -> None:
    ini = _initial_of(syl)
    if ini == "s" and syl.medial in _SIBILANT_PALATAL_MEDIALS:
        ini = "ɕ"
    if ini is not None:
        out.append((ini, 0))

    med = _MEDIAL_PHONEME[syl.medial]
    if ini is not None:
        if syl.medial == 7:  # ㅖ → ㅔ after any consonant onset
            med = "e"
        elif syl.medial == 19:  # ㅢ → ㅣ after any consonant onset
            med = "i"
        elif ini in ("dʑ", "tɕ͈", "tɕʰ") and syl.medial == 17:  # 쥬/쮸/츄 → 주/쭈/추
            med = "u"
    out.append((med, int(syl.stressed)))

    fin = _final_of(syl, word_nfc, pos)
    if fin is not None:
        out.append((fin, 0))


def phones(reading: str) -> Phones:
    """NFD Hangul word reading (with optional ``+``) → phonemes with stress level."""
    plain_nfc = unicodedata.normalize("NFC", reading.replace("+", ""))
    entry = LEXICON.get(plain_nfc)
    if entry is not None and "+" not in reading:
        return list(entry)

    syllables = _parse_syllables(reading)
    if not syllables:
        return []
    word_nfc = "".join(syl.char for syl in syllables)
    for target, replacement in _WORD_FIXES:
        start = 0
        while (at := word_nfc.find(target, start)) >= 0:
            for offset, ch in enumerate(replacement):
                code = ord(ch) - 0xAC00
                ini, rest = divmod(code, 21 * 28)
                med, fin = divmod(rest, 28)
                old = syllables[at + offset]
                syllables[at + offset] = _Syllable(ch, ini, med, fin, stressed=old.stressed)
            word_nfc = "".join(syl.char for syl in syllables)
            start = at + len(replacement)

    for pos in range(len(syllables) - 1):
        _apply_pair(syllables[pos], syllables[pos + 1], word_nfc, pos)

    out: Phones = []
    for pos, syl in enumerate(syllables):
        _emit_syllable(out, syl, word_nfc, pos)
    return out
