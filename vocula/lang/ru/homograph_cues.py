"""Context rules for frequent homographs, applied before the accentor and the dictionary."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

WINDOW = 6
SOON = 3
_WORD = re.compile(r"[а-яё+]+(?:-[а-яё+]+)*", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?…]")


@dataclass(frozen=True)
class Cue:
    """Choose ``reading`` if any of the conditions holds."""

    reading: str
    before: frozenset[str] = frozenset()  # previous word
    after: frozenset[str] = frozenset()  # next word
    after_ends: tuple[str, ...] = ()  # endings of the next word
    near: tuple[str, ...] = ()  # word stems within WINDOW
    near_words: frozenset[str] = frozenset()  # whole words within WINDOW
    soon_ends: tuple[str, ...] = ()  # endings of any of the next SOON words

    def fires(self, before: str, after: str, near: Sequence[str], soon: Sequence[str]) -> bool:
        return (
            before in self.before
            or (bool(self.soon_ends) and any(w.endswith(self.soon_ends) for w in soon))
            or after in self.after
            or (bool(self.after_ends) and after.endswith(self.after_ends))
            or any(w in self.near_words for w in near)
            or (bool(self.near) and any(w.startswith(self.near) for w in near))
        )


def _set(words: str) -> frozenset[str]:
    return frozenset(words.split())


def _stems(words: str) -> tuple[str, ...]:
    return tuple(words.split())


GENITIVE_BEFORE = _set(
    "от до из у около возле для без вокруг против среди после мимо вдоль напротив посреди "
    "центр центре центра центру окраине окраина жители жителей мэр мэра улицы улицах "
    "два три четыре оба полтора половина"
)
PLURAL_BEFORE = _set(
    "все эти те такие многие некоторые наши ваши свои мои твои другие разные крупные большие "
    "малые старые новые древние южные северные российские казахстанские"
)
PRESENT_PLURAL = ("ут", "ют", "ат", "ят")
COST_NEAR = _stems(
    "рубл тенге доллар евро копе денег деньг стоимост цена цену цены цене ценой ценник"
)
COST_WORDS = _set("сколько столько дорого дешево недорого недешево того ли копейки тысячу миллион")
PLACE_AFTER = _set("на в у возле около рядом перед за над под посреди вдоль среди")
PLACE_NEAR = _stems("полк столе холм берег углу окне подоконн очеред")
# subject after the verb: «стоит старый дом»
ADJ_ENDS = ("ий", "ый", "ой", "ая", "яя", "ое", "ие", "ые")
INFINITIVE_ENDS = ("ть", "ти", "чь", "ться", "тись")

CUES: dict[str, tuple[Cue, ...]] = {
    "города": (
        Cue("г+орода", before=GENITIVE_BEFORE),
        Cue("город+а", before=PLURAL_BEFORE, after_ends=PRESENT_PLURAL),
    ),
    "стоит": (
        # сколько стоит, не стоит на это смотреть
        Cue("ст+оит", before=COST_WORDS, after=COST_WORDS, soon_ends=INFINITIVE_ENDS),
        Cue("сто+ит", after=PLACE_AFTER),  # стоит на месте, стоят в очереди
        Cue("ст+оит", near=COST_NEAR),
        Cue("сто+ит", after_ends=ADJ_ENDS, near=PLACE_NEAR),
    ),
    "стоят": (
        # сколько стоит, не стоит на это смотреть
        Cue("ст+оят", before=COST_WORDS, after=COST_WORDS, soon_ends=INFINITIVE_ENDS),
        Cue("сто+ят", after=PLACE_AFTER),  # стоит на месте, стоят в очереди
        Cue("ст+оят", near=COST_NEAR),
        Cue("сто+ят", after_ends=ADJ_ENDS, near=PLACE_NEAR),
    ),
    "замок": (
        Cue(
            "зам+ок",
            near=_stems(
                "двер ключ повес навесн дверн кодов врезн запер отпер сарай сарая "
                "калитк чемодан сейф замочн"
            ),
        ),
        Cue(
            "з+амок",
            near=_stems(
                "древн старинн рыцар средневеков королев корол принц башн холм крепост "
                "песочн воздушн экскурси"
            ),
        ),
    ),
    "муки": (
        Cue(
            "мук+и",
            near=_stems(
                "пакет килограмм кило грамм стакан мешок мешк ложк тест сахар яиц яйц "
                "молок масл пшенич ржан блин пирог испеч просе магазин дрожж"
            ),
        ),
    ),
    "орган": (
        Cue(
            "орг+ан",
            near=_stems("собор костел церк органист музык концерт токкат бах клавиш"),
        ),
    ),
    "дороги": (
        Cue(  # на краю дороги, вдоль дороги: noun, «дор+оги»
            "дор+оги",
            before=GENITIVE_BEFORE
            | _set("краю край обочине обочина середине сторону стороне ремонт ремонта конца конце"),
        ),
        Cue(  # очень дороги, мне дороги: short adjective, «д+ороги»
            "д+ороги",
            before=_set(
                "слишком очень так весьма довольно сильно чересчур настолько более менее "
                "мне нам ему ей им тебе вам"
            ),
        ),
    ),
    "плачу": (
        Cue("пл+ачу", near=_stems("слез навзрыд горько рыда всхлип")),
        Cue(
            "плач+у",
            after=_set("за"),
            near=_stems(
                "деньг налог счет рубл тенге доллар штраф аренд кредит ипотек зарплат "
                "картой наличн взнос коммунал обед ужин проезд"
            ),
        ),
        Cue("пл+ачу", near=_stems("фильм книг грустн обид мелодрам сериал")),
    ),
    "стрелки": (
        Cue(
            "стр+елки",
            near=_stems(
                "часов часы часах компас указыва показыва прибор циферблат минутн "
                "спидометр переве железнодорож"
            ),
        ),
        Cue("стрелк+и", near=_stems("стреля винтов снайпер лучник отряд мишен")),
    ),
}


def _fold(word: str) -> str:
    return word.lower().replace("+", "").replace("ё", "е")


def context_reading(text: str, start: int, end: int, candidates: Sequence[str]) -> str | None:
    """Reading of the homograph ``text[start:end]`` from a context rule, or ``None``."""
    cues = CUES.get(_fold(text[start:end]))
    if not cues:
        return None
    lo = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    stop = _SENTENCE_END.search(text, end)
    hi = stop.start() if stop else len(text)
    left = [_fold(m.group()) for m in _WORD.finditer(text, lo, start)]
    right = [_fold(m.group()) for m in _WORD.finditer(text, end, hi)]
    before = left[-1] if left else ""
    after = right[0] if right else ""
    near = left[-WINDOW:] + right[:WINDOW]
    for cue in cues:
        if cue.reading in candidates and cue.fires(before, after, near, right[:SOON]):
            return cue.reading
    return None
