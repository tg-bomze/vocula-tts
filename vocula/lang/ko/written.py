"""Korean: dates, times, money, counters, units, acronyms and signs as Hangul words."""

from __future__ import annotations

import re

from .numbers import cardinal, digits, month_word, native, ordinal, ordinal_short

_LETTER_NAMES: dict[str, str] = {
    "a": "에이",
    "b": "비",
    "c": "씨",
    "d": "디",
    "e": "이",
    "f": "에프",
    "g": "지",
    "h": "에이치",
    "i": "아이",
    "j": "제이",
    "k": "케이",
    "l": "엘",
    "m": "엠",
    "n": "엔",
    "o": "오",
    "p": "피",
    "q": "큐",
    "r": "알",
    "s": "에스",
    "t": "티",
    "u": "유",
    "v": "브이",
    "w": "더블유",
    "x": "엑스",
    "y": "와이",
    "z": "지",
}

# Common loanwords/acronyms pronounced as words rather than letter-by-letter.
_LOANWORDS: dict[str, str] = {
    "ok": "오케이",
    "okay": "오케이",
    "wifi": "와이파이",
    "wi-fi": "와이파이",
    "app": "앱",
    "web": "웹",
    "ram": "램",
    "rom": "롬",
    "kpop": "케이팝",
    "k-pop": "케이팝",
}

_COMPAT_JAMO: dict[str, str] = {
    "ㄱ": "기역",
    "ㄲ": "쌍기역",
    "ㄴ": "니은",
    "ㄷ": "디귿",
    "ㄸ": "쌍디귿",
    "ㄹ": "리을",
    "ㅁ": "미음",
    "ㅂ": "비읍",
    "ㅃ": "쌍비읍",
    "ㅅ": "시옷",
    "ㅆ": "쌍시옷",
    "ㅇ": "이응",
    "ㅈ": "지읒",
    "ㅉ": "쌍지읒",
    "ㅊ": "치읓",
    "ㅋ": "키읔",
    "ㅌ": "티읕",
    "ㅍ": "피읖",
    "ㅎ": "히읗",
    "ㅏ": "아",
    "ㅐ": "애",
    "ㅑ": "야",
    "ㅒ": "얘",
    "ㅓ": "어",
    "ㅔ": "에",
    "ㅕ": "여",
    "ㅖ": "예",
    "ㅗ": "오",
    "ㅘ": "와",
    "ㅙ": "왜",
    "ㅚ": "외",
    "ㅛ": "요",
    "ㅜ": "우",
    "ㅝ": "워",
    "ㅞ": "웨",
    "ㅟ": "위",
    "ㅠ": "유",
    "ㅡ": "으",
    "ㅢ": "의",
    "ㅣ": "이",
}

# Korean grammatical particles/endings that stay glued to a preceding noun/number/acronym.
_PARTICLES: tuple[str, ...] = (
    *("에서부터", "으로부터", "이라고", "이라며", "이라서", "이라도", "이라는", "이지만"),
    *("입니다", "입니까", "이에요", "예요", "에서", "에게", "한테", "으로", "부터", "까지"),
    *("마다", "처럼", "보다", "밖에", "이나", "이랑", "하고", "조차", "마저", "만의", "만은"),
    *("만이", "만을", "에도", "에는", "에만", "은", "는", "이", "가", "을", "를", "에", "의"),
    *("도", "만", "로", "와", "과", "랑", "나", "씩", "쯤", "요"),
)
_PARTICLE_ALT = "|".join(sorted(map(re.escape, _PARTICLES), key=len, reverse=True))
# A counter match is valid only if no Hangul syllable immediately follows, or a particle follows.
_COUNTER_TAIL = rf"(?:(?P<part>{_PARTICLE_ALT})(?![가-힣])|(?![가-힣]))"

# Native Korean counters (1..99 take 한/두/세/네/스무…). Longest first.
_NATIVE_COUNTERS: tuple[str, ...] = (
    *("시간", "마리", "켤레", "송이", "자루", "그루", "조각", "그릇", "접시", "바퀴", "가지"),
    *("군데", "개", "명", "살", "잔", "병", "권", "장", "대", "채", "벌", "알", "곳", "달"),
)
_NATIVE_COUNTER_RE = re.compile(
    rf"(?<!\d)(?P<n>\d{{1,2}})\s*(?P<c>{'|'.join(_NATIVE_COUNTERS)}){_COUNTER_TAIL}"
)
_ORDINAL_RE = re.compile(rf"(?<!\d)(?P<n>\d{{1,3}})\s*번째{_COUNTER_TAIL}")
_ORDINAL_SHORT_RE = re.compile(rf"(?<!\d)(?P<n>\d{{1,2}})째{_COUNTER_TAIL}")

# Hours ("3시" → "세 시", "14시" → "십사 시").
_HOUR_RE = re.compile(rf"(?<!\d)(?P<h>[01]?\d|2[0-4])\s*시{_COUNTER_TAIL}")
# Months ("6월" → "유월", "10월" → "시월").
_MONTH_RE = re.compile(rf"(?<!\d)(?P<m>1[0-2]|0?[1-9])\s*월{_COUNTER_TAIL}")

# Units and currencies written with symbols or Latin letters.
_UNITS: dict[str, str] = {
    "km/h": "킬로미터 퍼 아워",
    "m/s": "미터 퍼 세컨드",
    "km²": "제곱킬로미터",
    "m²": "제곱미터",
    "cm²": "제곱센티미터",
    "m³": "세제곱미터",
    "kHz": "킬로헤르츠",
    "MHz": "메가헤르츠",
    "GHz": "기가헤르츠",
    "Hz": "헤르츠",
    "kW": "킬로와트",
    "MW": "메가와트",
    "kcal": "킬로칼로리",
    "km": "킬로미터",
    "cm": "센티미터",
    "mm": "밀리미터",
    "ms": "밀리초",
    "kg": "킬로그램",
    "mg": "밀리그램",
    "ml": "밀리리터",
    "mL": "밀리리터",
    "TB": "테라바이트",
    "GB": "기가바이트",
    "MB": "메가바이트",
    "KB": "킬로바이트",
    "°C": "도",
    "℃": "도",
    "°F": "화씨 도",
    "℉": "화씨 도",
    "°": "도",
    "%p": "퍼센트포인트",
    "%": "퍼센트",
    "L": "리터",
    "m": "미터",
    "g": "그램",
}
_CURRENCIES_PRE: dict[str, str] = {
    "₩": "원",
    "$": "달러",
    "US$": "달러",
    "€": "유로",
    "¥": "엔",
    "£": "파운드",
}
_CURRENCIES_POST: dict[str, str] = {
    "KRW": "원",
    "USD": "달러",
    "EUR": "유로",
    "JPY": "엔",
    "CNY": "위안",
}
_ALL_POST_UNITS = {**_UNITS, **_CURRENCIES_POST}
_UNIT_ALT = "|".join(re.escape(k) for k in sorted(_ALL_POST_UNITS, key=len, reverse=True))
_PRE_CURR_ALT = "|".join(re.escape(k) for k in sorted(_CURRENCIES_PRE, key=len, reverse=True))

_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_PRE_MONEY_RE = re.compile(
    rf"(?<![\w.])(?P<cur>{_PRE_CURR_ALT})\s*(?P<num>{_NUM_CORE}){_COUNTER_TAIL}"
)
_UNIT_NUM_RE = re.compile(
    rf"(?<![\w.])(?P<minus>(?<!\S)[-−](?=\d))?(?P<num>{_NUM_CORE})\s*"
    rf"(?P<scale>조|억|만|천)?\s*(?P<unit>{_UNIT_ALT})(?![A-Za-z0-9]){_COUNTER_TAIL}"
)

_ISO_DATE_RE = re.compile(
    r"(?<![\d.-])(?P<y>\d{4})[.-](?P<m>0?[1-9]|1[0-2])[.-](?P<d>0?[1-9]|[12]\d|3[01])\.?(?!\d)"
)
_CLOCK_RE = re.compile(
    r"(?<![\w:])(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d))?(?![\d:])"
)
_PHONE_RE = re.compile(
    r"(?<![\w+])(?:\+82[-\s]?)?0\d{1,2}[-\s]\d{3,4}[-\s]\d{4}(?!\d)"
)
_RANGE_RE = re.compile(
    rf"(?<![\w.])(?P<a>{_NUM_CORE})\s*[~∼–]\s*(?P<b>{_NUM_CORE})(?!\d)"
)
_PLAIN_NUM_RE = re.compile(
    r"(?<!\d)(?P<minus>(?<!\S)[-−](?=\d))?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?"
)
_LINK_RE = re.compile(r"(?<![\w@])(?:https?://|www\.)[^\s<>\"()]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"(?<![\w.@-])[A-Za-z0-9_][\w.-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_LATIN_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")
_LAUGH_RE = re.compile(r"ㅋ{2,}|ㅎ{2,}")
_JAMO_RE = re.compile(f"[{''.join(map(re.escape, _COMPAT_JAMO))}]")


def _read_number_str(raw: str, *, minus: bool = False) -> str:
    clean_raw = raw.replace(",", "")
    prefix = "마이너스 " if minus else ""
    if "." in clean_raw:
        whole, frac = clean_raw.split(".", 1)
        leading_zero = len(whole) > 1 and whole.startswith("0")
        left = digits(whole, phone=True) if leading_zero else cardinal(int(whole))
        return f"{prefix}{left} 점 {digits(frac)}"
    if len(clean_raw) > 1 and clean_raw.startswith("0"):
        return f"{prefix}{digits(clean_raw, phone=True)}"
    return f"{prefix}{cardinal(int(clean_raw))}"


def _hour_words(hour: int) -> str:
    if 1 <= hour <= 12:
        return f"{native(hour, determiner=True)} 시"
    return f"{cardinal(hour)} 시"


def _say_clock(match: re.Match[str]) -> str:
    hour, minute = int(match["h"]), int(match["m"])
    parts = [_hour_words(hour)]
    if minute:
        parts.append(f"{cardinal(minute)} 분")
    if match["s"] and int(match["s"]):
        parts.append(f"{cardinal(int(match['s']))} 초")
    return " " + " ".join(parts) + " "


def _say_iso_date(match: re.Match[str]) -> str:
    year, month, day = int(match["y"]), int(match["m"]), int(match["d"])
    return f" {cardinal(year)}년 {month_word(month)} {cardinal(day)}일 "


def _say_phone(match: re.Match[str]) -> str:
    groups = re.findall(r"\d+", match[0])
    out: list[str] = []
    for index, group in enumerate(groups):
        if index == 0 and match[0].lstrip().startswith("+"):
            out.append(f"플러스 {cardinal(int(group))}")
        else:
            out.append(digits(group, phone=True))
    return " " + " ".join(out) + " "


def _dictate_addr(text: str) -> str:
    text = re.sub(r"^https?://", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[?#].*$", "", text).strip("/")
    if text.lower().startswith("www."):
        text = text[4:]
    symbols = {".": " 점 ", "/": " 슬래시 ", "@": " 골뱅이 ", "-": " 다시 ", "_": " 언더바 "}
    return "".join(symbols.get(ch, ch) for ch in text)


def _spell_latin(word: str) -> str:
    low = word.lower()
    if low in _LOANWORDS:
        return _LOANWORDS[low]
    return "".join(_LETTER_NAMES.get(ch, "") for ch in low)


def _replace_latin(text: str) -> str:
    """Expand Latin words/acronyms into Hangul; glue particles, space other Hangul words."""

    def repl(match: re.Match[str]) -> str:
        spoken = _spell_latin(match[0])
        if not spoken:
            return " "
        after = text[match.end() :]
        if after and "가" <= after[0] <= "힣":
            if re.match(rf"(?:{_PARTICLE_ALT})(?![가-힣])", after):
                return spoken
            return spoken + " "
        return spoken

    return _LATIN_RE.sub(repl, text)


def speak(text: str) -> str:
    """Expand URLs, dates, clock times, counters, units, numbers, Latin and jamo into Hangul."""
    text = _LINK_RE.sub(lambda m: _dictate_addr(m[0]), text)
    text = _EMAIL_RE.sub(lambda m: _dictate_addr(m[0]), text)

    if any(ch.isdigit() for ch in text):
        text = _PHONE_RE.sub(_say_phone, text)
        text = _ISO_DATE_RE.sub(_say_iso_date, text)
        text = _CLOCK_RE.sub(_say_clock, text)
        text = _RANGE_RE.sub(lambda m: f"{m['a']}에서 {m['b']}", text)
        text = _PRE_MONEY_RE.sub(
            lambda m: f" {_read_number_str(m['num'])} {_CURRENCIES_PRE[m['cur']]}{m['part'] or ''}",
            text,
        )
        text = _UNIT_NUM_RE.sub(
            lambda m: (
                f" {_read_number_str(m['num'], minus=bool(m['minus']))}"
                f"{m['scale'] or ''} "
                f"{_UNITS.get(m['unit']) or _CURRENCIES_POST[m['unit']]}{m['part'] or ''}"
            ),
            text,
        )
        text = _ORDINAL_RE.sub(
            lambda m: f" {ordinal(int(m['n']))}{m['part'] or ''}",
            text,
        )
        text = _ORDINAL_SHORT_RE.sub(
            lambda m: f" {ordinal_short(int(m['n']))}{m['part'] or ''}",
            text,
        )
        text = _MONTH_RE.sub(
            lambda m: f" {month_word(int(m['m']))}{m['part'] or ''}",
            text,
        )
        text = _HOUR_RE.sub(
            lambda m: f" {_hour_words(int(m['h']))}{m['part'] or ''}",
            text,
        )
        text = _NATIVE_COUNTER_RE.sub(
            lambda m: f" {native(int(m['n']), determiner=True)} {m['c']}{m['part'] or ''}",
            text,
        )
        text = _PLAIN_NUM_RE.sub(
            lambda m: _read_number_str(
                m["int"] + (f".{m['frac']}" if m["frac"] else ""),
                minus=bool(m["minus"]),
            ),
            text,
        )

    text = text.replace("&", " 앤드 ").replace("=", " 는 ")
    text = re.sub(r"\+(?![가-힣\u1161-\u1175])", " 플러스 ", text)
    if re.search(r"[A-Za-z]", text):
        text = _replace_latin(text)
    text = _LAUGH_RE.sub(
        lambda m: " " + ("크" if m[0][0] == "ㅋ" else "흐") * min(len(m[0]), 4) + " ",
        text,
    )
    if _JAMO_RE.search(text):
        text = _JAMO_RE.sub(lambda m: _COMPAT_JAMO[m[0]], text)
    return text
