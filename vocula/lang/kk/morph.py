"""Cheap Kazakh morphology for language detection of words without Kazakh-only letters."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from .letters import KK_ONLY
from .numbers import attach, final_class, harmony
from .stress import lexicon

# Frequent stems (verbs, nouns, adjectives) written without Kazakh-only letters that are not
# in the stress lexicon as bare forms. Own list (MIT).
STEMS: frozenset[str] = frozenset(
    (
        "бар кел кет ал бер бол жаз айт ат сат тап жина ойна баста бас жыла жарыс отыр жат жет ет "
        "де же сал сана тара ауыр ауыс ауыстыр аш жап жау тарт тос ки жу жуын оз сез кез кездес "
        "кеш кес тер жар жарай дайын дайында жаса сына сыйла ойла орында айнал ара кара сапар дос "
        "бауыр ауыл бала ана апа ата жол жас жер жыл тау су ас ай ой той ел ер мал тас сан арман "
        "адам жан дала таза жаман бос сау аман сары ала тар жиналыс жина жыр сыр ойын сабан "
        "мектеп машина спорт сабаз жаса жасыр сатыл тауар базар дастархан шай жара тамаша сыра "
        "оян тара жуан жуас ерте кеше бала балапан аяз сызба сыз жаба жабыл ашыл салын тартыл "
        "жазыл айтыл сатып алып бара келе жата отыра тура жасала"
    ).split()
)

_BACK_VOWELS = frozenset("аоыұя")
_FRONT_VOWELS = frozenset("еәөүі")
_VOWELS = frozenset("аоыұяеәөүіиуюэё")
_RU_ONLY = frozenset("ъьёщэвфцч")

Allomorphs = Callable[[str], tuple[str, ...]]


def _row(stem: str) -> str:
    return harmony(stem)


def _pick(stem: str, back: str, front: str) -> str:
    return back if _row(stem) == "back" else front


def _cls(stem: str) -> str:
    return final_class(stem)


def _ends_l(stem: str) -> bool:
    return stem.endswith("л")


def _nominal(morpheme: str) -> Allomorphs:
    def allowed(stem: str) -> tuple[str, ...]:
        forms = {attach(stem, morpheme)[len(stem) :]}
        if morpheme in ("dat", "loc", "abl", "acc") and stem[-1:] in "ыі":
            forms.add(attach(stem, morpheme, after_possessive=True)[len(stem) :])
        return tuple(forms)

    return allowed


def _three_way(back_v: str, back_n: str, back_k: str, front_v: str, front_n: str, front_k: str):
    """After vowels and л р у й / after м н ң ж з / after voiceless (negation, personal)."""

    def allowed(stem: str) -> tuple[str, ...]:
        cls = _cls(stem)
        if cls in ("V", "S"):
            return (_pick(stem, back_v, front_v),)
        if cls in ("N", "Z"):
            return (_pick(stem, back_n, front_n),)
        return (_pick(stem, back_k, front_k),)

    return allowed


def _after_vowel(vowel_form_back: str, vowel_form_front: str, cons_back: str, cons_front: str):
    def allowed(stem: str) -> tuple[str, ...]:
        if stem[-1:] in _VOWELS - frozenset("уи"):
            return (_pick(stem, vowel_form_back, vowel_form_front),)
        return (_pick(stem, cons_back, cons_front),)

    return allowed


def _voiced_or_not(voiced_back: str, voiced_front: str, k_back: str, k_front: str):
    def allowed(stem: str) -> tuple[str, ...]:
        if _cls(stem) == "K":
            return (_pick(stem, k_back, k_front),)
        return (_pick(stem, voiced_back, voiced_front),)

    return allowed


def _plain(*forms: str) -> Allomorphs:
    return lambda stem: forms


def _harmonic(back: str, front: str) -> Allomorphs:
    return lambda stem: (_pick(stem, back, front),)


def _derivational_la(stem: str) -> tuple[str, ...]:
    """Denominal verbs and the plural/adjective -лар/-лы pattern: ла/да/та."""
    cls = _cls(stem)
    if cls == "K":
        return (_pick(stem, "та", "те"),)
    if cls in ("N", "Z") or _ends_l(stem):
        return (_pick(stem, "да", "де"),)
    return (_pick(stem, "ла", "ле"),)


def _adjective_ly(stem: str) -> tuple[str, ...]:
    cls = _cls(stem)
    if cls == "K":
        return (_pick(stem, "ты", "ті"),)
    if cls in ("N", "Z") or _ends_l(stem):
        return (_pick(stem, "ды", "ді"),)
    return (_pick(stem, "лы", "лі"),)


def _passive(stem: str) -> tuple[str, ...]:
    if stem[-1:] in _VOWELS:
        return ("л", "н")
    if _ends_l(stem):
        return (_pick(stem, "ын", "ін"),)
    return (_pick(stem, "ыл", "іл"),)


# (name, allomorph function, diagnostic): diagnostic suffixes are verbal or personal endings
# Russian never has; they alone (with a Kazakh-shaped stem) give score 1.
_RULES: tuple[tuple[str, Allomorphs, bool], ...] = (
    ("pers1sg", _three_way("мын", "бын", "пын", "мін", "бін", "пін"), True),
    ("pers1pl", _three_way("мыз", "быз", "пыз", "міз", "біз", "піз"), True),
    ("pers2pl", _harmonic("сыз", "сіз"), True),
    ("past", _voiced_or_not("ды", "ді", "ты", "ті"), True),
    ("past1sg", _voiced_or_not("дым", "дім", "тым", "тім"), True),
    ("past1pl", _voiced_or_not("дық", "дік", "тық", "тік"), True),
    ("present", _after_vowel("й", "й", "а", "е"), False),
    ("neg", _three_way("ма", "ба", "па", "ме", "бе", "пе"), True),
    ("converb", _after_vowel("п", "п", "ып", "іп"), True),
    ("participle", _after_vowel("йтын", "йтін", "атын", "етін"), True),
    ("past_part", _voiced_or_not("ған", "ген", "қан", "кен"), True),
    ("future", _after_vowel("р", "р", "ар", "ер"), False),
    ("neg_future", _three_way("мас", "бас", "пас", "мес", "бес", "пес"), True),
    ("conditional", _harmonic("са", "се"), True),
    ("optative", _after_vowel("йын", "йін", "айын", "ейін"), True),
    ("verbal_noun", _plain("у"), False),
    ("passive", _passive, False),
    ("reciprocal", _after_vowel("с", "с", "ыс", "іс"), False),
    ("causative", _voiced_or_not("дыр", "дір", "тыр", "тір"), False),
    ("causative_t", _after_vowel("т", "т", "", ""), False),
    ("verbalizer", _derivational_la, False),
    ("pl", _nominal("pl"), True),
    ("poss1sg", _after_vowel("м", "м", "ым", "ім"), True),
    ("poss1pl", _after_vowel("мыз", "міз", "ымыз", "іміз"), True),
    ("poss3", _nominal("poss3"), False),
    ("dat", _nominal("dat"), True),
    ("loc", _nominal("loc"), True),
    ("abl", _nominal("abl"), True),
    ("acc", _nominal("acc"), False),
    ("ins", _nominal("ins"), True),
    ("adjective", _adjective_ly, False),
    ("privative", _harmonic("сыз", "сіз"), False),
    ("agent", _harmonic("шы", "ші"), False),
    ("adverb", _harmonic("ша", "ше"), False),
    ("similative", _voiced_or_not("дай", "дей", "тай", "тей"), False),
)
# Stems of every row and final-sound class: their allomorphs enumerate all suffix strings.
_PROBES = ("бала", "алты", "бас", "ат", "жол", "он", "аз", "екі", "кет", "кел", "ел", "мен", "кез")
_SUFFIXES: tuple[tuple[str, str, Allomorphs, bool], ...] = tuple(
    sorted(
        (
            (suffix, name, allowed, diagnostic)
            for name, allowed, diagnostic in _RULES
            for suffix in {s for probe in _PROBES for s in allowed(probe)}
            if suffix and not set(suffix) & set(KK_ONLY)
        ),
        key=lambda item: -len(item[0]),
    )
)
_MAX_DEPTH = 5
# Morphotactics: which suffix may directly follow which (inner -> outer). A chain that breaks
# the order (``да+т+а+се+т`` for ``датасет``) is not Kazakh.
_DERIVATION = frozenset(["verbalizer", "passive", "reciprocal", "causative", "causative_t"])
_TENSE = frozenset(
    (
        "present future converb participle past_part conditional optative neg_future verbal_noun "
        "past past1sg past1pl"
    ).split()
)
_PERSON = frozenset(["pers1sg", "pers1pl", "pers2pl"])
_NOMINAL_DERIVATION = frozenset(["adjective", "privative", "agent", "adverb", "similative"])
_CASE = frozenset(["dat", "loc", "abl", "acc", "ins"])
_POSSESSIVE = frozenset(["poss1sg", "poss1pl", "poss3"])
_NOMINAL = frozenset({"pl"}) | _POSSESSIVE | _CASE
_FOLLOWS: dict[str, frozenset[str]] = {
    **{name: _DERIVATION | {"neg"} | _TENSE for name in _DERIVATION},
    "neg": _TENSE | _PERSON,
    "present": _PERSON | {"past"},  # бар+а+мын, бар+а+ды
    "converb": frozenset({"past"}),  # бар+ып+ты
    "conditional": frozenset({"poss1sg", "poss1pl"}),  # бар+са+м
    "future": _PERSON | _NOMINAL,
    "neg_future": _PERSON | _NOMINAL,
    "optative": frozenset(),
    "participle": _NOMINAL | _PERSON,
    "past_part": _NOMINAL | _PERSON | {"adjective"},
    "verbal_noun": _NOMINAL,
    **{name: frozenset() for name in ("past", "past1sg", "past1pl", *_PERSON)},
    **{name: _NOMINAL | _NOMINAL_DERIVATION | {"verbalizer"} for name in _NOMINAL_DERIVATION},
    "pl": _POSSESSIVE | _CASE | _PERSON,  # бала+лар+ы+на, дос+тар+мыз
    **{name: _CASE | _PERSON for name in _POSSESSIVE},
    **{name: frozenset() for name in _CASE},
}
# One-letter derivational suffixes on two-letter stems match too much (би+н+у for ``бину``).
_SHORT = frozenset(["passive", "reciprocal", "causative_t"])
# Outermost suffixes that personal names never carry: a capitalised sentence-initial word
# ending in one of them is an inflected common word (``Балалар``, ``Бардым``), not a name.
INFLECTIONS: frozenset[str] = frozenset(
    "pers1sg pers1pl pers2pl past past1sg past1pl pl poss1sg poss1pl dat loc abl ins".split()
)
# Voicing before a vowel-initial suffix: жап -> жабыл, тап -> табу, кетік -> кетігі.
_VOICED = {"б": "п", "г": "к"}


def _known(stem: str) -> bool:
    from .detect import KK_COMMON  # cyclic at import time

    return stem in STEMS or stem in KK_COMMON or stem in lexicon()


def _bases(stem: str, suffix: str) -> tuple[str, ...]:
    if suffix[:1] in _VOWELS and stem[-1:] in _VOICED:
        return (stem, stem[:-1] + _VOICED[stem[-1]])
    return (stem,)


def _search(form: str, depth: int, outer: str | None = None) -> tuple[int, bool, str]:
    """``(score, diagnostic, outermost suffix)`` for ``form`` = stem + at least one suffix;
    ``outer`` is the suffix already peeled off ``form`` (it must be allowed after ours)."""
    best = (0, False, "")
    for suffix, name, allowed, diagnostic in _SUFFIXES:
        if not form.endswith(suffix) or len(form) - len(suffix) < 2:
            continue
        if outer is not None and outer not in _FOLLOWS[name]:
            continue
        for stem in _bases(form[: -len(suffix)], suffix):
            if suffix not in allowed(stem) or (name in _SHORT and len(stem) < 3):
                continue
            if _known(stem) or (depth + 1 < _MAX_DEPTH and _search(stem, depth + 1, name)[0] == 2):
                if outer is not None or name in INFLECTIONS:
                    return 2, True, name
                if best[0] < 2:
                    best = (2, True, name)  # keep looking for an inflectional reading
            if diagnostic and best == (0, False, "") and len(stem) >= 2:
                best = (0, True, name)
    return best


def kazakh_shape(word: str) -> bool:
    """A native-looking word: no Russian-only letters, vowel harmony (no back and front
    vowels together), ``о`` only in the first syllable, at least two vowels."""
    if set(word) & _RU_ONLY:
        return False
    vowels = [ch for ch in word if ch in _VOWELS]
    if len(vowels) < 2:
        return False
    if set(vowels) & _BACK_VOWELS and set(vowels) & _FRONT_VOWELS:
        return False
    return "о" not in vowels[1:] and "ө" not in vowels[1:]


@cache
def analyze(word: str) -> tuple[int, str]:
    """``(score, outermost suffix name)`` for one word (``README.md`` of the package); the name is
    ``""`` when no suffix chain was found."""
    word = word.lower().replace("+", "").replace("\u0301", "")
    if len(word) < 3 or not word.isalpha():
        return 0, ""
    found, diagnostic, outer = _search(word, 0)
    if found == 2:
        return 2, outer
    if diagnostic and len(word) >= 5 and kazakh_shape(word):
        return 1, outer
    return 0, ""


def score(word: str) -> int:
    """Kazakh morphology evidence for one word: 2, 1 or 0 (``README.md`` of the package)."""
    return analyze(word)[0]
