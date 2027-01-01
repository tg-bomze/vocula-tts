"""Nouns that agree with numbers: declension paradigms with stress."""

from __future__ import annotations

from dataclasses import dataclass, field

CASES: tuple[str, ...] = ("nom", "gen", "dat", "acc", "ins", "prep")
CASE_INDEX: dict[str, int] = {case: index for index, case in enumerate(CASES)}
_VOWEL_LETTERS = frozenset("аеёиоуыэюя")


def plain(word: str) -> str:
    """Lowercase word without stress marks."""
    return word.replace("+", "").lower()


@dataclass(frozen=True)
class Noun:
    """Paradigm: ``gender`` is m, f, n or p (plural only); forms carry stress marks."""

    gender: str
    animate: bool
    stressed: tuple[str, ...]
    few_stressed: str
    forms: tuple[str, ...] = field(init=False, repr=False)
    few: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.stressed) != 12:
            raise ValueError(f"12 forms are needed, not {len(self.stressed)}: {self.stressed}")
        object.__setattr__(self, "forms", tuple(map(plain, self.stressed)))
        object.__setattr__(self, "few", plain(self.few_stressed))

    def form(self, plural: bool, case: str, stressed: bool = False) -> str:
        """Form for number ``plural`` and case ``case``."""
        cells = self.stressed if stressed else self.forms
        return cells[CASE_INDEX[case] + (6 if plural else 0)]

    def counting(self, stressed: bool = False) -> str:
        """Form after 2–4 in the nominative/accusative."""
        return self.few_stressed if stressed else self.few


# Endings per declension type: singular nom…prep | plural nom…prep; "0" is a zero ending.
_ENDINGS: dict[str, str] = {
    "м": "0 а у 0 ом е | ы ов ам ы ами ах",
    "м-а": "0 а у 0 ом е | а ов ам а ами ах",  # дом+а, век+а
    "м-г": "0 а у 0 ом е | и ов ам и ами ах",  # ур+оки
    "м-ж": "0 а у 0 ом е | и ей ам и ами ах",  # этаж+и, этаж+ей
    "м-ц": "0 а у 0 ем е | ы ев ам ы ами ах",  # м+есяцев
    "м-ь": "ь я ю ь ем е | и ей ям и ями ях",
    "ж": "а ы е у ой е | ы 0 ам ы ами ах",
    "ж-г": "а и е у ой е | и 0 ам и ами ах",  # шт+уки
    "ж-ц": "а ы е у ей е | ы 0 ам ы ами ах",  # стран+ицей
    "ж-ч": "а и е у ей е | и 0 ам и ами ах",  # т+ысячей
    "ж-я": "я и е ю ей е | и ь ям и ями ях",
    "ж-ия": "я и и ю ей и | и й ям и ями ях",
    "ж-ь": "ь и и ь ью и | и ей ям и ями ях",
    "с": "о а у о ом е | а 0 ам а ами ах",
    "с-ие": "е я ю е ем и | я й ям я ями ях",
}
_STEM_STRESS = "ssssss|ssssss"
_SLOTS: dict[str, int] = {
    **{case: index for case, index in CASE_INDEX.items()},
    **{f"{case}.pl": index + 6 for case, index in CASE_INDEX.items()},
}


def _accent(ending: str) -> str:
    """Stressed ending: "+" before the first vowel; "ё" needs no mark."""
    if "ё" in ending:
        return ending
    for index, char in enumerate(ending):
        if char in _VOWEL_LETTERS:
            return f"{ending[:index]}+{ending[index:]}"
    raise ValueError(f"stress on an ending without a vowel: {ending!r}")


def _paradigm(
    stem: str,
    gender: str,
    kind: str,
    stress: str = _STEM_STRESS,
    *,
    animate: bool = False,
    nom: str | None = None,
    plural: str | None = None,
    special: dict[str, str] | None = None,
    few: str | None = None,
) -> Noun:
    """Build a paradigm.

    ``stem`` — stressed stem (for stem-stressed forms); ``stress`` — one letter per cell:
    ``s`` — stressed stem, ``e`` — stressed ending. ``nom`` — nominative singular with a fleeting
    vowel (``посёлок`` for stem ``посёлк``), ``plural`` — the six plural forms as one string,
    ``special`` — individual cells (``"gen.pl": "л+ет"``), ``few`` — the counting form.
    """
    endings = ["" if part == "0" else part for part in _ENDINGS[kind].replace("|", " ").split()]
    marks = stress.replace("|", "")
    bare_stem = stem.replace("+", "")
    given = {_SLOTS[slot] for slot in special or ()}
    cells: list[str] = []
    for slot, (ending, mark) in enumerate(zip(endings, marks, strict=True)):
        if slot in given:
            cells.append("")  # filled from ``special``
        elif mark == "s":
            cells.append(stem + ending)
        elif slot == CASE_INDEX["ins"] and ending in ("ем", "ей"):
            cells.append(bare_stem + "ё" + ending[1:])  # рублём, статьёй
        else:
            cells.append(bare_stem + _accent(ending))
    if nom is not None:
        cells[0] = nom
    if gender == "m":  # masculine acc. sg. = nom., or gen. if animate
        cells[CASE_INDEX["acc"]] = cells[CASE_INDEX["gen"] if animate else CASE_INDEX["nom"]]
    if plural is not None:
        cells[6:] = plural.split()
    for slot, word in (special or {}).items():
        cells[_SLOTS[slot]] = word
    if gender == "p":
        cells[:6] = cells[6:]
    return Noun(gender, animate, tuple(cells), few or cells[CASE_INDEX["gen"]])


def _indeclinable(word: str, gender: str) -> Noun:
    return Noun(gender, False, (word,) * 12, word)


def _measure_word(stem: str) -> Noun:
    """Unit of measure ending in a hard consonant: д+оллар, д+олларов."""
    return _paradigm(stem, "m", "м")


def _counted_like_nominative(stem: str) -> Noun:
    """Unit whose genitive plural equals the nominative singular: пять гигаб+айт."""
    return _paradigm(stem, "m", "м", special={"gen.pl": stem})


_SHIFT_TO_PLURAL_ENDING = "ssssss|eeeeee"  # д+ом — дом+а
_SHIFT_FROM_NOMINATIVE = "seesee|eeeeee"  # р+убль — рубл+я
_SINGULAR_ON_ENDING = "eeeeee|ssssss"  # глав+а — гл+авы
_MIXED_PLURAL = "ssssss|seesee"  # ч+асти — част+ей

_LEXICON: tuple[Noun, ...] = (
    # money
    _paradigm("р+убл", "m", "м-ь", _SHIFT_FROM_NOMINATIVE),
    _paradigm("коп+ейк", "f", "ж-г", special={"gen.pl": "коп+еек"}),
    _indeclinable("+евро", "m"),
    _indeclinable("тенг+е", "m"),
    _paradigm("ти+ын", "m", "м"),
    _paradigm("ю+ан", "m", "м-ь"),
    _paradigm("гр+ивн", "f", "ж", special={"gen.pl": "гр+ивен"}),
    _paradigm("л+ир", "f", "ж"),
    _paradigm("р+упи", "f", "ж-ия"),
    # time
    _paradigm("г+од", "m", "м", _MIXED_PLURAL, special={"prep": "год+у", "gen.pl": "л+ет"}),
    _paradigm("ч+ас", "m", "м", _SHIFT_TO_PLURAL_ENDING, few="час+а"),
    _paradigm("мин+ут", "f", "ж"),
    _paradigm("сек+унд", "f", "ж"),
    _paradigm("миллисек+унд", "f", "ж"),
    _paradigm("дн", "m", "м-ь", _SHIFT_FROM_NOMINATIVE, nom="д+ень"),
    _paradigm("нед+ел", "f", "ж-я"),
    _paradigm("м+ил", "f", "ж-я"),
    _paradigm("м+есяц", "m", "м-ц"),
    _paradigm("с+утк", "p", "ж-г", special={"gen.pl": "с+уток"}),
    _paradigm("в+ек", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    # counting
    _paradigm("т+онн", "f", "ж"),
    _paradigm("един+иц", "f", "ж-ц"),
    _paradigm("килокал+ори", "f", "ж-ия"),
    _paradigm("дж+оул", "m", "м-ь"),
    _paradigm("килодж+оул", "m", "м-ь"),
    _paradigm("килопаск+ал", "m", "м-ь"),
    _paradigm("мегапаск+ал", "m", "м-ь"),
    _indeclinable("пром+илле", "n"),
    Noun(
        "f",
        False,
        (
            *("лошад+иная с+ила", "лошад+иной с+илы", "лошад+иной с+иле", "лошад+иную с+илу"),
            *("лошад+иной с+илой", "лошад+иной с+иле", "лошад+иные с+илы", "лошад+иных с+ил"),
            *("лошад+иным с+илам", "лошад+иные с+илы", "лошад+иными с+илами", "лошад+иных с+илах"),
        ),
        "лошад+иные с+илы",
    ),
    _paradigm("шт+ук", "f", "ж-г"),
    _paradigm("р+аз", "m", "м", "ssssss|eseeee", special={"gen.pl": "р+аз"}),
    _paradigm(
        "челов+ек", "m", "м", animate=True, plural="л+юди челов+ек челов+екам люд+ей людьм+и л+юдях"
    ),
    _paradigm(
        "ребёнк",
        "m",
        "м",
        animate=True,
        nom="ребёнок",
        plural="д+ети дет+ей д+етям дет+ей детьм+и д+етях",
    ),
    _paradigm("м+ест", "n", "с", "ssssss|eseeee"),
    _paradigm("ч+исл", "n", "с", _SINGULAR_ON_ENDING, special={"gen.pl": "ч+исел"}),
    # addresses and documents
    _paradigm("стро+ени", "n", "с-ие"),
    _paradigm("эт+аж", "m", "м-ж", _SHIFT_FROM_NOMINATIVE),
    _paradigm("д+ом", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    _paradigm("т+ом", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    _paradigm("н+омер", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    _paradigm("к+орпус", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    _paradigm("г+ород", "m", "м-а", _SHIFT_TO_PLURAL_ENDING),
    _paradigm("посёлк", "m", "м-г", nom="посёлок"),
    _paradigm("пере+улк", "m", "м-г", nom="пере+улок"),
    _paradigm("рис+унк", "m", "м-г", nom="рис+унок"),
    _paradigm("ур+ок", "m", "м-г"),
    Noun(
        "f",
        False,
        (
            *("н+абережная", "н+абережной", "н+абережной", "н+абережную", "н+абережной"),
            *("н+абережной", "н+абережные", "н+абережных", "н+абережным", "н+абережные"),
            *("н+абережными", "н+абережных"),
        ),
        "н+абережные",
    ),
    _indeclinable("шосс+е", "n"),
    _paradigm("респ+ублик", "f", "ж-г"),
    _paradigm("полуг+оди", "n", "с-ие"),
    _paradigm("ст+епен", "f", "ж-ь", _MIXED_PLURAL),
    _paradigm("гр+упп", "f", "ж"),
    _paradigm("т+ысяч", "f", "ж-ч"),
    _paradigm("гл+ав", "f", "ж", _SINGULAR_ON_ENDING),
    _paradigm("стран+иц", "f", "ж-ц"),
    _paradigm("+улиц", "f", "ж-ц"),
    _paradigm("кварт+ир", "f", "ж"),
    _paradigm("шк+ол", "f", "ж"),
    _paradigm("табл+иц", "f", "ж-ц"),
    _paradigm("стать", "f", "ж-я", "eeeeee|eeeeee", special={"gen.pl": "стат+ей"}),
    _paradigm("ч+аст", "f", "ж-ь", _MIXED_PLURAL),
    _paradigm("пл+ощад", "f", "ж-ь", _MIXED_PLURAL),
    _paradigm("+област", "f", "ж-ь", _MIXED_PLURAL),
    _paradigm("дер+евн", "f", "ж-я", _MIXED_PLURAL, special={"gen.pl": "дерев+ень"}),
    _paradigm("с+ери", "f", "ж-ия"),
    # units of measure, currencies and orders of magnitude
    *map(
        _measure_word,
        [
            "д+оллар",
            "ц+ент",
            "п+енс",
            "ф+унт",
            "проц+ент",
            "килом+етр",
            "м+етр",
            "сантим+етр",
            "миллим+етр",
            "л+итр",
            "миллил+итр",
            "килогр+амм",
            "гр+амм",
            "миллигр+амм",
            "гр+адус",
            "гект+ар",
            "п+ункт",
            "б+алл",
            "кл+асс",
            "рай+он",
            "просп+ект",
            "сез+он",
            "эт+ап",
            "разд+ел",
            "кварт+ал",
            "т+ур",
            "съ+езд",
            "р+аунд",
            "к+урс",
            "бульв+ар",
            "микрорай+он",
            "+офис",
            "подъ+езд",
            "экземпл+яр",
            "обор+от",
            "уд+ар",
            "ман+ат",
            "микром+етр",
            "наном+етр",
            "микрогр+амм",
            "килов+атт-ч+ас",
            "миллиамп+ер-ч+ас",
            "милли+он",
            "милли+ард",
            "трилли+он",
        ],
    ),
    *map(
        _counted_like_nominative,
        [
            "б+айт",
            "килоб+айт",
            "мегаб+айт",
            "гигаб+айт",
            "тераб+айт",
            "килоб+ит",
            "мегаб+ит",
            "гигаб+ит",
            "в+атт",
            "килов+атт",
            "мегав+атт",
            "гигав+атт",
            "в+ольт",
            "амп+ер",
            "г+ерц",
            "килог+ерц",
            "мегаг+ерц",
            "гигаг+ерц",
            "дециб+ел",
        ],
    ),
)

# Adjectives for area and volume units: stem and endings.
_ADJECTIVE_ENDINGS: dict[str, str] = {
    "hard": "ый ого ому ый ым ом ые ых ым ые ыми ых",
    "velar": "ий ого ому ий им ом ие их им ие ими их",
}
_MEASURE_ADJECTIVES: tuple[tuple[str, str], ...] = (("квадр+атн", "hard"), ("куб+ическ", "velar"))
_MEASURED_NOUNS: tuple[str, ...] = ("метр", "километр", "сантиметр", "миллиметр")


def _registry() -> dict[str, Noun]:
    table = {plain(noun.stressed[0]): noun for noun in _LEXICON}
    for stem, kind in _MEASURE_ADJECTIVES:
        adjective = [stem + ending for ending in _ADJECTIVE_ENDINGS[kind].split()]
        for base in _MEASURED_NOUNS:
            noun = table[base]
            cells = tuple(f"{a} {n}" for a, n in zip(adjective, noun.stressed, strict=True))
            few = f"{adjective[6 + CASE_INDEX['gen']]} {noun.stressed[CASE_INDEX['gen']]}"
            table[f"{plain(adjective[0])} {base}"] = Noun(noun.gender, noun.animate, cells, few)
    return table


NOUNS: dict[str, Noun] = _registry()
# Any form (without stress) → lemma: «рублями» → «рубль».
FORMS: dict[str, str] = {}
for _lemma, _noun in NOUNS.items():
    for _form in _noun.forms:
        FORMS.setdefault(_form, _lemma)
del _lemma, _noun, _form
