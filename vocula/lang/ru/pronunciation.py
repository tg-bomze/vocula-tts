"""Orthographic layer of Russian pronunciation: how a word is read "by its letters"."""

from __future__ import annotations

import re
from functools import cache

# --- exception markup -----------------------------------------------------------------------

# markup capital → (written letter, spoken letter)
_MARKUP: dict[str, tuple[str, str]] = {
    "Э": ("е", "э"),
    "Ш": ("ч", "ш"),
    "Х": ("г", "х"),
    "В": ("г", "в"),
}


def _decode(entry: str) -> tuple[str, str]:
    """Markup entry → (spelling, reading)."""
    written = "".join(_MARKUP[c][0] if c in _MARKUP else c for c in entry)
    spoken = "".join(_MARKUP[c][1] if c in _MARKUP else c for c in entry)
    return written, spoken


def _table(block: str) -> dict[str, str]:
    """Block of entries separated by spaces and newlines → spelling: reading."""
    return dict(_decode(entry) for entry in block.split())


def _words(block: str) -> frozenset[str]:
    """Block of space-separated words → set."""
    return frozenset(block.split())


# Whole words (lower case, «ё» as is).
_WHOLE_WORDS = _table(
    """
    Што Штоб Штобы ниШто неШто конеШно нароШно боХ
    кафЭ шоссЭ пюрЭ купЭ тирЭ турнЭ кашнЭ пенснЭ кабарЭ рЭлЭ резюмЭ атЭлье фрикасЭ безЭ
    интЭрвью дЭкольтЭ крЭдо рЭгби дЭрби дЭнди сЭлфи
    критЭрий критЭрия критЭрии критЭриев критЭрию критЭрием критЭриям критЭриями критЭриях
    артЭрий бактЭрий
    лотЭрея лотЭреи лотЭрею лотЭреей лотЭрей лотЭреям лотЭреями лотЭреях
    """
)

# Noun stems: hard «е» in loanwords, «г» as «в», «чн» as «шн».
_NOUN_STEMS = _table(
    """
    тЭст интЭрнЭт модЭл отЭл компьютЭр мЭнЭджЭр мЭнЭджмЭнт бизнЭс тЭндЭнци тЭннис тЭмп
    стЭнд свитЭр дЭтЭктив антЭнн лидЭр рЭйтинг брЭнд трЭнд слЭнг гаджЭт хакЭр тостЭр
    постЭр кластЭр бартЭр блогЭр кЭтчуп кЭмпинг фЭйк модЭм тЭмбр партЭр диспансЭр
    бутЭрброд интЭрвал интЭрфЭйс тЭзис пастЭл модЭрн дЭмпинг бЭстсЭллЭр тЭнт
    тЭстировани тЭстировщик
    коктЭйл тЭстЭр тЭндЭр хостЭл мотЭл бордЭл тоннЭл туннЭл пантЭр контЭйнЭр стЭйк стЭнт
    протЭз протЭзировани стрЭсс блЭндЭр гЭндЭр хЭйтЭр рЭпЭр рЭйв трЭк трЭкЭр трЭйлЭр
    бЭйдж бЭйджик гЭймЭр лЭйбл апгрЭйд дЭдлайн дЭвайс мЭссЭнджЭр маркетплЭйс плЭйлист
    топмЭнЭджЭр бизнЭсмЭн фитнЭс тЭннисист тЭннисистк брЭндинг сЭрвЭр вЭб вЭбсайт вЭбинар
    кЭшбэк кЭшбЭк кЭйс флЭшк тЭг хЭштЭг рЭсЭпшн рЭсЭпшен
    генЭтик фонЭтик синтЭтик эстЭтик синтЭз протЭин стюардЭсс шедЭвр аутсайдЭр
    дЭтЭктор протЭктор интЭрьер экстЭрьер кодЭкс индЭкс индЭксаци артЭри бактЭри
    альтЭрнатив интЭнсив потЭнциал идЭнтификатор идЭнтификаци
    сеВодн яиШниц сквореШник
    """
)

_ADJECTIVE_STEMS = _table(
    """
    скуШн прачеШн сеВодняшн тЭстов компьютЭрн модЭльн тЭннисн
    коктЭйльн отЭльн тЭндЭрн тоннЭльн туннЭльн контЭйнЭрн стрЭссов гЭндЭрн сЭрвЭрн
    брЭндов трЭндов генЭтическ фонЭтическ синтЭтическ эстЭтическ эстЭтичн лотЭрейн
    бактЭриальн альтЭрнативн интЭнсивн потЭнциальн адЭкватн неадЭкватн идЭнтичн
    """
)

# Endings with which a stem is recognized: without them «тесто» would match «тест» + «о».
# "-" is the zero ending.
_NOUN_ENDINGS = "- а у ом е ы и ов ой ою ам ами ах ь ей ю ью я ем ям ями ях"
_ADJECTIVE_ENDINGS = (
    "о а ы ый ий ой ая яя ое ее ые ие ого его ому ему ым им ом ем ую юю ых их ыми ими ей"
)


def _endings(block: str) -> frozenset[str]:
    return frozenset("" if item == "-" else item for item in block.split())


@cache
def _stems() -> tuple[dict[str, tuple[str, frozenset[str]]], int]:
    """Stem → (stem reading, allowed endings); plus the length of the longest ending."""
    nouns, adjectives = _endings(_NOUN_ENDINGS), _endings(_ADJECTIVE_ENDINGS)
    table: dict[str, tuple[str, frozenset[str]]] = {}
    for stems, endings in ((_NOUN_STEMS, nouns), (_ADJECTIVE_STEMS, adjectives)):
        for written, spoken in stems.items():
            if written in table:
                raise AssertionError(f"stem {written!r} is listed twice")
            table[written] = (spoken, endings)
    return table, max(len(ending) for ending in nouns | adjectives)


def _exception(plain: str) -> str | None:
    """Reading of an exception word or a word with an exception stem (longest stem wins)."""
    whole = _WHOLE_WORDS.get(plain)
    if whole is not None:
        return whole
    table, longest = _stems()
    for size in range(min(longest, len(plain) - 1) + 1):
        stem = plain[: len(plain) - size]
        found = table.get(stem)
        if found is not None and plain[len(stem) :] in found[1]:
            return found[0] + plain[len(stem) :]
    return None


# --- consonant clusters ---------------------------------------------------------------------

# Adjective and adverb tails before which «тск»/«дск» is read «цк» (детский, городской).
_SK_TAILS = "ий ая ое ие ого ому ом ой ую их им ими а у е"


def _cluster_rule(group: str, spoken: str, right: str) -> tuple[re.Pattern[str], str]:
    """Cluster simplification rule. In ``group``, «Т» is «т» or «д». ``right`` is what must
    follow the cluster: ``""`` — anything, ``"#"`` — end of word, ``"#прил"`` — one of the
    ``_SK_TAILS`` (or nothing) and end of word; otherwise space-separated continuations."""
    core = re.escape(group).replace("Т", "[тд]")
    if right == "#":
        tail = "$"
    elif right == "#прил":
        tail = "(?=(?:" + "|".join(_SK_TAILS.split()) + ")?$)"
    elif right:
        tail = "(?=" + "|".join(right.split()) + ")"
    else:
        tail = ""
    return re.compile(core + tail), spoken


# Order matters: each rule sees the output of the previous ones.
_CLUSTERS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    _cluster_rule(*rule)
    for rule in (
        ("ться", "ца", "#"),  # учиться
        ("тся", "ца", "#"),  # учится
        ("вств", "ств", ""),  # чувство, здравствуй
        ("стск", "ск", ""),  # туристский
        ("нТ", "н", "ск ц"),  # гигантский, голландцы
        ("нтг", "нг", ""),  # рентген
        ("ндш", "нш", ""),  # ландшафт
        ("стн", "сн", ""),  # честный
        ("здн", "зн", ""),  # поздно
        ("стл", "сл", ""),  # счастливый
        ("лнц", "нц", ""),  # солнце
        ("рдц", "рц", ""),  # сердце
        ("Тств", "цтв", ""),  # детство
        ("Тск", "цк", "#прил"),  # детский, городской
    )
)

# Words in -ого/-его where «г» is read as [ɡ].
KEEP_G: frozenset[str] = _words(
    "ого много немного строго нестрого убого дорого недорого полого отлого разлого"
)


def spoken_spelling(plain: str) -> str:
    """The spelling by which the word ``plain`` is read (lower case, no "+").

    The number of vowel letters does not change. If it is read as written, ``plain`` is returned.
    """
    spelled = _exception(plain) or plain
    for pattern, spoken in _CLUSTERS:
        spelled = pattern.sub(spoken, spelled)
    if spelled[-3:] in ("ого", "его") and plain not in KEEP_G:
        spelled = spelled[:-2] + "во"
    return spelled


# --- function words -------------------------------------------------------------------------


# Words whose unstressed «о» is not reduced: conjunctions, particles, indeclinable loanwords.
NONREDUCING: frozenset[str] = _words("но то что чтоб радио какао трио кредо боа")

# Prepositions and negations. They precede their host; if they are stressed themselves
# (н+а дом, н+е был), the following unstressed word attaches to them.
PROCLITICS: frozenset[str] = _words(
    """
    без безо в во для до за из изо к ко на над надо о об обо от ото по под подо пред предо
    при про с со у через сквозь между перед передо не ни
    """
)

# Particles that attach to the previous word.
ENCLITICS: frozenset[str] = _words("бы б же ж ли ль")
