"""Word-level language detection for Russian/Kazakh code-switching."""

from __future__ import annotations

import gzip
import re
from collections.abc import Sequence
from functools import cache, lru_cache
from typing import Literal

from ..common.assets import optional_text
from . import morph
from .assets import NOT_HYBRID
from .letters import KK_ONLY, fold_homoglyphs
from .stress import WORD_CACHE
from .stress import lexicon as kk_lexicon

Language = Literal["ru", "kk"]

RU_ONLY = frozenset("ъьёщэвфцч")
_KK_ONLY = frozenset(KK_ONLY)
_CYRILLIC = re.compile(r"^[а-яёәғқңөұүһі]+$")
_CONSONANTS = "бвгғджзйклмнңпрстфхһцчшщ"
_INITIAL_CLUSTER = re.compile(rf"^[{_CONSONANTS}][бвгджзклмнпрстфхцчшщ]")
_FINAL_DOUBLE = re.compile(r"([бвгджзклмнпрстфхцчшщ])\1$")
_RU_ENDINGS = re.compile(
    r"(?:ого|его|ому|ему|ыми|ими|ться|тся|ешь|ишь|ющий|ющая|ющее|ющие|ащий|ящий|ость|ение|ание|"
    r"ский|ская|ское|ские|цкий|ный|ная|ное|ные|ях|ям|ями|ами)$"
)

# Frequent Kazakh words spelt only with letters shared with Russian (words with Kazakh-only
# letters are dropped below: rule 1 already decides them).
_KK_COMMON_WORDS = (
    "бар мен сен ол олар бен пен ма ме ба бе па пе деп деген дейді деді еді екен емес жоқ болды "
    "болса болып болу болады болар болмайды бола бойынша сол осы мына сонда осында содан сосын "
    "сондай сонымен онда оны оның олардың оларды оған жыл жылы жер жерде жол жас жан жаз жеке "
    "жеті сегіз отыз алты елу жиырма алпыс сексен бес екі ал алу алды алады алып бала балалар ата "
    "ана аға апа ел елде елдер ет етеді етіп ету жасады жасау жасалды айту айтты айтып айтады "
    "келе келеді келді келіп кел кет кетті кетеді берді береді беру беріп тек тағы бас басы басты "
    "сан саны түрде жатыр отыр тұр кез кезде бері кейін арасында туралы жөнінде қазір маған саған "
    "алайда "
    "оған сені мені біз сіз сіздер біздер ау ауа ауыл тау су ой той ойын жаса жасы адам адамдар "
    "заман жастар ас ата кеше биыл рахмет жарайды бол"
).split()
KK_COMMON: frozenset[str] = frozenset(w for w in _KK_COMMON_WORDS if not set(w) & set(KK_ONLY))
# Frequent Russian words spelt only with shared letters.
RU_COMMON: frozenset[str] = frozenset(
    (
        "и в во на с со к ко по о об от до за из у не ни же ли бы что это как так все он она оно "
        "они мы вы я ты его ее их был была были было есть нет но или если уже ещё еще где когда "
        "там тут здесь кто то при через после около для без над под между про году года год лет "
        "рублей рубля тысяч тысячи человек раз время только можно нужно надо очень тоже также "
        "который которая которые которых этот эта эти этом этой том той тот так как будет быть "
        "дом год раз день чем сам вот вам нам мне мой моя наш ваш свой сейчас"
    ).split()
)
# Shared spelling, both languages use it often: decided by context only.
# ``не`` is Russian "not" and Kazakh "what": the clause decides.
AMBIGUOUS: frozenset[str] = frozenset(["а", "да", "та", "те", "он", "не"])
# Kazakh forms of address used inside Russian speech as well (``Апа, ты где?``): one of them
# is enough to treat the utterance as code-switched (``frontend.multilingual``).
ADDRESS_TERMS: frozenset[str] = frozenset(
    (
        "апа апай ағай аға ата әже әпке тәте айналайын бауырым досым достар балам балалар жаным "
        "қызым ұлым інім бауырлар"
    ).split()
)

# High-frequency Kazakh formulas (greetings, thanks, farewells, yes/no) that are evidence of
# Kazakh on their own, even inside Russian speech (``Ладно, сау бол.``, ``Спасибо. Рахмет!``),
# although some of their words are also Russian forms (сау) or monosyllables (бол).
# ``frontend.multilingual`` matches them on untagged words, case-insensitively: a formula of
# several words anywhere inside one clause, a one-word formula only when it is the whole
# clause (``Рахмет!``, ``…, жарайды?``). Curated: nothing here is plausible Russian.
KK_FORMULAS: tuple[tuple[str, ...], ...] = tuple(
    tuple(phrase.split())
    for phrase in (
        # several words
        "сау бол",
        "сау болыңыз",
        "сау болыңдар",
        "сау болсын",
        "сау тұр",
        "сау тұрыңыз",
        "аман бол",
        "аман болыңыз",
        "қош бол",
        "қош болыңыз",
        "қош келдіңіз",
        "қайырлы таң",
        "қайырлы күн",
        "қайырлы кеш",
        "қайырлы түн",
        "сәлеметсіз бе",
        "сәлеметсің бе",
        "ештеңе етпейді",
        "көп рахмет",
        "үлкен рахмет",
        "рахмет сізге",
        "рахмет саған",
        "ал енді",
        "жақсы ма",
        "құдай қаласа",
        # one word = the whole clause
        "рахмет",
        "рақмет",
        "жарайды",
        "жарайсың",
        "мархабат",
        "жақсы",
        "иә",
        "жоқ",
        "болды",
        "әрине",
        "тамаша",
        "бәрекелді",
        "сәлем",
        "кешіріңіз",
        "кешірші",
        "құттықтаймын",
        "аман-есен",
    )
)

# Kazakh case/possessive/plural affixes after a Russian stem (интернетте, магазинге).
HYBRID_AFFIX = re.compile(
    r"(?:ға|ге|қа|ке|да|де|та|те|дан|ден|тан|тен|нан|нен|ның|нің|дың|дің|тың|тің|ны|ні|ды|ді|"
    r"ты|ті|мен|бен|пен|лар|лер|дар|дер|тар|тер|сы|сі|ы|і|ында|інде|ындағы|індегі|дағы|"
    r"дегі|тағы|тегі|ын|ін|ына|іне|ынан|інен|ымен|імен|сын|сін|сына|сіне|сынан|сінен|сымен|"
    r"сімен)$"
)


@cache
def not_hybrid() -> frozenset[str]:
    """Kazakh words that look like a Russian word form + affix (несі = нёс + і, бедері =
    бёдер + і): attested in Kazakh text while the stem never occurs there on its own.
    Reviewed candidates from a mixed-text corpus (``assets.NOT_HYBRID``)."""
    text = optional_text(NOT_HYBRID, "some Kazakh words may be read as Russian")
    lines = (line.strip() for line in text.splitlines())
    return frozenset(line for line in lines if line and not line.startswith("#"))


@cache
def _ru_dictionary() -> frozenset[str]:
    """Russian word forms from the Russian stress dictionary (``ru.assets.STRESS_DICTIONARY``)."""
    try:
        from ..common.assets import locate
        from ..ru.assets import STRESS_DICTIONARY
    except ModuleNotFoundError:
        return frozenset()
    data = locate(STRESS_DICTIONARY).read_bytes()
    words: set[str] = set()
    for line in gzip.decompress(data).decode("utf-8").splitlines():
        for reading in line.split(" "):
            words.add(reading.replace("+", "").replace("ё", "е"))
    return frozenset(words)


def _in_ru(word: str) -> bool:
    return word.replace("ё", "е") in _ru_dictionary()


def _ru_pattern(word: str) -> bool:
    if any(ch in RU_ONLY for ch in word):
        return True
    return bool(
        _INITIAL_CLUSTER.match(word) or _FINAL_DOUBLE.search(word) or _RU_ENDINGS.search(word)
    )


@lru_cache(maxsize=WORD_CACHE)
def word_language(word: str) -> Language | None:
    """``"kk"``, ``"ru"`` or ``None`` (undecidable without context) for one word."""
    folded = fold_homoglyphs(word).lower().replace("+", "").replace("́", "")
    folded = folded.strip("-")
    if not folded:
        return None
    if any(ch in _KK_ONLY for ch in folded):
        return "kk"
    if "-" in folded:
        parts = [word_language(part) for part in folded.split("-") if part]
        if "kk" in parts:
            return "kk"
        return "ru" if parts and all(part == "ru" for part in parts) else None
    if not _CYRILLIC.match(folded.replace("-", "")):
        return None
    if _ru_pattern(folded):
        return "ru"
    if folded in AMBIGUOUS:
        return None
    if folded in KK_COMMON:
        return "kk"
    if folded in RU_COMMON:
        return "ru"
    in_kk = folded in kk_lexicon()
    in_ru = _in_ru(folded)
    if in_kk and not in_ru:
        return "kk"
    if in_ru and not in_kk:
        return "ru"
    if not in_kk and not in_ru:
        if split_hybrid(folded) is not None:
            return "ru"
        if morph.score(folded) > 0:
            return "kk"
    return None


@lru_cache(maxsize=WORD_CACHE)
def split_hybrid(word: str, *, exceptions: bool = True) -> tuple[str, str] | None:
    """``(Russian stem, Kazakh affix)`` for words like интернетте, else ``None``.

    ``exceptions=False`` ignores the ``not_hybrid`` list (used to build it)."""
    lower = word.lower()
    if exceptions and lower in not_hybrid():
        return None
    for size in range(6, 0, -1):
        stem, affix = lower[:-size], lower[-size:]
        if len(stem) < 3 or not HYBRID_AFFIX.fullmatch(affix):
            continue
        if _in_ru(stem) and stem not in kk_lexicon() and affix_fits(stem, affix):
            return word[:-size], word[-size:]
    return None


_VOWELS = frozenset("аәеёиоөуұүыіэюя")
_BACK_VOWELS = frozenset("аёоуұыюя")
# Kazakh nominal affixes (back-vowel forms) allowed after a stem ending in each sound class:
# voicing assimilation and the nasal rules of plural, genitive, accusative, dative,
# locative, ablative, 3rd-person possessive and instrumental (+ locative/relative chains).
_AFFIXES_AFTER: dict[str, frozenset[str]] = {
    "vowel": frozenset("лар ның ны ға да дан сы мен дағы сын сына сынан сымен".split()),
    "р/й": frozenset("лар дың ды ға да дан ы мен ында ындағы дағы".split()),
    "л": frozenset("дар дың ды ға да дан ы мен ында ындағы дағы".split()),
    "nasal": frozenset("дар ның ды ға да нан ы бен ында ындағы дағы".split()),
    "з/ж": frozenset("дар дың ды ға да дан ы бен ында ындағы дағы".split()),
    "voiceless": frozenset("тар тың ты қа та тан ы пен ында ындағы тағы".split()),
}
# After a consonant, the 3rd-person possessive -ы/-і takes further cases (отчеты+н, +на, ...).
_POSSESSIVE_CHAIN = frozenset("ын ына ынан ымен".split())
_FRONT_FORM = str.maketrans("аығқ", "еігк")


def _sound_class(stem: str) -> str:
    last = stem[-1]
    if last in _VOWELS:
        return "vowel"
    if last in "рй":
        return "р/й"
    if last == "л":
        return "л"
    if last in "мнң":
        return "nasal"
    if last in "зж":
        return "з/ж"
    return "voiceless"  # incl. a Russian final б в г д, devoiced (заводқа, брифингте)


def affix_fits(stem: str, affix: str) -> bool:
    """Whether ``affix`` is the Kazakh allomorph a nominal ``stem`` takes (интернет+те,
    полиция+ға), by the stem's final sound and its last vowel. Kazakh verb forms and
    inflected native words that only look like a Russian word + affix fail: баста+ды (after
    a vowel the accusative is -ны), мере+ке (the dative after a vowel is -ге)."""
    sound = _sound_class(stem)
    allowed = _AFFIXES_AFTER[sound] | (_POSSESSIVE_CHAIN if sound != "vowel" else frozenset())
    front = frozenset(a.translate(_FRONT_FORM) for a in allowed)
    last_vowel = next((ch for ch in reversed(stem) if ch in _VOWELS), "а")
    if last_vowel == "е":
        # е may be an unwritten ё (отчет = отчёт), which Kazakh treats as a back vowel:
        # отчетты, самолетқа. No native word has a back affix after е, so both forms fit.
        return affix in allowed or affix in front
    return affix in (allowed if last_vowel in _BACK_VOWELS else front)


def resolve(
    words: Sequence[str], default: Language = "kk", threshold: float = 0.5
) -> list[Language]:
    """Languages for all words of a clause: undecided words follow the clause majority.

    The share of unambiguous Kazakh words among decided words above ``threshold`` makes the
    clause Kazakh; with no decided words the ``default`` is used.
    """
    decided: list[Language | None] = [word_language(word) for word in words]
    known = [lang for lang in decided if lang is not None]
    if known:
        share = sum(lang == "kk" for lang in known) / len(known)
        context: Language = "kk" if share > threshold else "ru"
        if share == threshold:
            context = default
    else:
        context = default
    return [lang if lang is not None else context for lang in decided]
