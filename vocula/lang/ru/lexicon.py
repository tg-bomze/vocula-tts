"""Russian stress dictionary and function words that never take stress."""

from __future__ import annotations

import gzip
from collections.abc import Mapping
from functools import cache

from ..common.assets import locate, optional_text
from .assets import STRESS_DICTIONARY, STRESS_EXTRA

VOWELS = "аеёиоуыэюя"
STRESS = "+"

# --- function words ---------------------------------------------------------------------------
# Unstressed prepositions, conjunctions and particles. Words that can also be stressed («да»,
# «что», «то», «надо») are not included.
_PREPOSITIONS = (
    "без безо в во для до за из изо к ко на над о об обо от ото по под подо пред предо при про "
    "с со у"
)
_CONJUNCTIONS_AND_PARTICLES = "и а но ни не же ж ли ль бы б"
CLITICS: frozenset[str] = frozenset(f"{_PREPOSITIONS} {_CONJUNCTIONS_AND_PARTICLES}".split())
# Unstressed after a hyphen: «кто-то», «давай-ка», «где-либо», «всё-таки».
ENCLITICS: frozenset[str] = frozenset(("то", "ка", "либо", "нибудь", "таки"))
# Unstressed before a hyphen: «кое-кто», «кой-где».
PROCLITICS: frozenset[str] = frozenset(("кое", "кой"))
# After «не» the stress moves to the particle: «н+е был», «н+е было», «н+е были».
NE_STRESSED: frozenset[str] = frozenset(("был", "было", "были"))


def fold(word: str) -> str:
    """Dictionary key: lower case, no "+", «ё» → «е»."""
    return word.lower().replace(STRESS, "").replace("ё", "е")


def canonical(stressed: str) -> str:
    """Drop a redundant "+" before «ё» (and «Ё»): «ё» is stressed without it."""
    for letter in ("ё", "Ё"):
        stressed = stressed.replace(STRESS + letter, letter)
    return stressed


def implied(word: str) -> str | None:
    """Stress that is clear without a dictionary: a word with «ё» (that is the reading) or with a
    single vowel ("+" before it). Otherwise ``None``. The result is lower case."""
    lower = word.lower()
    if "ё" in lower:
        return lower
    positions = [index for index, char in enumerate(lower) if char in VOWELS]
    if len(positions) != 1:
        return None
    (at,) = positions
    return f"{lower[:at]}{STRESS}{lower[at:]}"


def apply(word: str, reading: str) -> str:
    """Transfer "+" and «ё» from a lower-case reading onto ``word``, keeping letter case.

    Letters of ``reading`` (without "+") are matched to letters of ``word`` in order; an
    upper-case letter in the word makes the reading's letter upper case.
    """
    pieces: list[str] = []
    letter = 0
    for char in reading:
        if char != STRESS:
            if word[letter].isupper():
                char = char.upper()
            letter += 1
        pieces.append(char)
    return "".join(pieces)


def content_parts(word: str) -> list[str]:
    """Hyphen-separated parts of the word in lower case; an unstressed part is an empty string.

    Unstressed are function words (``CLITICS``) in any position, ``ENCLITICS`` when not first
    and ``PROCLITICS`` when not last: «кое-кто» → ``["", "кто"]``, «кто-то» → ``["кто", ""]``.
    """
    pieces = word.lower().split("-")
    last = len(pieces) - 1

    def unstressed(index: int, piece: str) -> bool:
        if piece in CLITICS:
            return True
        if index > 0 and piece in ENCLITICS:
            return True
        return index < last and piece in PROCLITICS

    return ["" if unstressed(i, piece) else piece for i, piece in enumerate(pieces)]


# --- frequent homograph readings --------------------------------------------------------
# Patronymics: the dictionary also knows rare stresses; only the standard one is kept.
_PATRONYMIC_READINGS = (
    "андр+еевич алекс+еевна констант+инович ром+анович ив+анович п+авлович +игоревич "
    "дм+итриевич гл+ебович"
)
# Homographs whose dictionary entry lists the rare meaning first.
_FREQUENT_READINGS = (
    "п+осле г+ода год+у д+ома вр+емени вод+ы г+ости с+амого с+амом с+амой пот+ом пор+а сад+у "
    "берег+у в+ечера моём нём с+емью лес+у семь+и объём подъём п+ятой пол+у ед+ы в+ека так+ая "
    "том+у должн+о м+ало н+ачал п+ередал светл+о широк+о ч+асти с+оли б+оли к+ости ж+еня"
)
PATRONYMICS: dict[str, str] = {fold(r): r for r in _PATRONYMIC_READINGS.split()}
PREFERRED: dict[str, str] = {fold(r): r for r in _FREQUENT_READINGS.split()} | PATRONYMICS


# --- corrections ------------------------------------------------------------------------
_ADJECTIVE = "ый ая ое ые ого ой ому ую ым ом ых ыми"
_MASCULINE = "- а у ом е ы ов ам ами ах"
# "stem: endings", "-" is the zero ending. In compounds both dictionary files and the stress model
# tend to put the stress on the joint («виде+офайл») instead of the second word.
_CORRECTIONS = f"""
киберсп+орт: - а у ом е
киберспорт+ивн: {_ADJECTIVE}
киберспортсм+ен: {_MASCULINE}
киберспортсм+енк: а и е у ой ам ами ах
киберпрест+упник: {_MASCULINE.replace("ы", "и")}
киберпрест+упност: ь и ью
киберор+ужи: е я ю ем и
киберугр+оз: - а ы е у ой ам ами ах
кибербезоп+асност: ь и ью
биобезоп+асност: ь и ью
биодост+упност: ь и ью
биодеград+аци: я и ю ей
биоэтан+ол: - а у ом е
видеок+адр: {_MASCULINE}
видеок+урс: {_MASCULINE}
видеос+ервис: {_MASCULINE}
видеоф+айл: {_MASCULINE}
видеоур+ок: {_MASCULINE.replace("ы", "и")}
видеоконфер+енци: я и ю ей й ям ями ях
видеообращ+ени: е я ю ем и й ям ями ях
видеопот+ок: {_MASCULINE.replace("ы", "и")}
видеоред+актор: {_MASCULINE}
видеорегистр+атор: {_MASCULINE}
видеосюж+ет: {_MASCULINE}
видеотрансл+яци: я и ю ей й ям ями ях
видеоформ+ат: {_MASCULINE}
гидроаккумул+ятор: {_MASCULINE}
гиперкомпенс+аци: я и ю ей
гипердиагн+остик: а и е у ой
госномер+: ов ам ами ах
евросов+ет: - а у ом е
кардиомиопат+и: я и ю ей й
кинопр+еми: я и ю ей й ям ями ях
кинонагр+ад: - а ы е у ой ам ами ах
микрогравит+аци: я и ю ей
микрокомпь+ютерн: {_ADJECTIVE}
микрокред+ит: {_MASCULINE}
микрокредитов+ани: е я ю ем и
микроокруж+ени: е я ю ем и
микрофин+ансов: {_ADJECTIVE}
микрофинанс+ировани: е я ю ем и
мультисенс+орн: {_ADJECTIVE}
нейросет+: ей
телесет+: ей
"""


def _expand(block: str) -> dict[str, str]:
    """Lines "stem: endings" → key (``fold``): reading."""
    table: dict[str, str] = {}
    for line in block.split("\n"):
        stem, _, endings = line.partition(":")
        for ending in endings.split():
            reading = stem + ("" if ending == "-" else ending)
            table[fold(reading)] = reading
    return table


CORRECTIONS: dict[str, str] = _expand(_CORRECTIONS)


def _arrange(key: str, readings: tuple[str, ...]) -> tuple[str, ...]:
    """Reading order of one dictionary line after the ``PREFERRED`` and ``PATRONYMICS`` fixes."""
    favourite = PREFERRED.get(key)
    if favourite is None:
        return readings
    if favourite in readings:
        return (favourite, *(r for r in readings if r != favourite))
    if key in PATRONYMICS:
        return (favourite,)
    return readings


@cache
def stress_extra() -> dict[str, tuple[str, ...]]:
    """Words outside the downloaded dictionary that ``accent.onnx`` stresses wrong («лук+ошки»):
    key (``fold``) → the right reading (``assets.STRESS_EXTRA``, one reading per line)."""
    text = optional_text(STRESS_EXTRA, "rare Russian words are stressed by the model only")
    return {fold(line): (line,) for line in text.split()}


# Locative of place names, stressed on the ending: «Ростов-на-Дон+у».
_PLACE_PARTS: dict[str, str] = {"дону": "дон+у"}


def _complete(reading: str, table: Mapping[str, tuple[str, ...]]) -> str:
    """Stress the parts of a hyphenated reading that follow its stressed part: the dictionary
    marks one stress per entry («г+усь-хрустальный»), but both words are stressed in speech.
    Parts before the stressed one («бледно-р+озовый») and function parts stay as they are."""
    parts = reading.split("-")
    content = content_parts(reading.replace("+", ""))
    stressed = False
    for index, part in enumerate(parts):
        if "+" in part or "ё" in part:
            stressed = True
        elif stressed and content[index] and sum(char in VOWELS for char in part) > 1:
            found = _PLACE_PARTS.get(part) or table.get(fold(part), ("",))[0]
            if found.replace("+", "") == part:
                parts[index] = found
    return "-".join(parts)


@cache
def stress_lexicon() -> dict[str, tuple[str, ...]]:
    """Dictionary "key (``fold``) → readings", frequent first, with ``stress_extra`` and
    ``CORRECTIONS`` added and the second stress of hyphenated words restored. One shared object:
    do not mutate. The file is downloaded on first use (``assets.STRESS_DICTIONARY``)."""
    text = gzip.decompress(locate(STRESS_DICTIONARY).read_bytes()).decode("utf-8")
    table: dict[str, tuple[str, ...]] = {}
    for line in text.splitlines():
        readings = tuple(line.split(" "))
        key = fold(readings[0])
        table[key] = _arrange(key, readings)
    for key, readings in stress_extra().items():
        table.setdefault(key, readings)
    table.update({key: (reading,) for key, reading in CORRECTIONS.items()})
    for key, readings in table.items():
        if "-" in key:
            table[key] = tuple(_complete(reading, table) for reading in readings)
    return table
