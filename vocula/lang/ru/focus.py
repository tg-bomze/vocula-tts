"""The word a Russian yes/no question is about: it carries the rise of the tone."""

from __future__ import annotations

from collections.abc import Container, Sequence

# Predicates that are not verbs, and verbs whose forms change the stem («могу» — «можешь»).
PREDICATES: frozenset[str] = frozenset(
    (
        *("можно", "нужно", "надо", "нельзя", "есть", "нет", "правда", "пора", "возможно"),
        *("должен", "должна", "должно", "должны", "готов", "готова", "готово", "готовы"),
        *("уверен", "уверена", "уверены", "согласен", "согласна", "согласны", "удобно"),
        *("свободен", "свободна", "свободно", "свободны", "знаком", "знакома", "знакомы"),
        *("занят", "занята", "занято", "заняты", "понятно", "видно", "слышно"),
        *("нужен", "нужна", "нужны", "открыт", "открыта", "открыто", "открыты"),
        *("закрыт", "закрыта", "закрыто", "закрыты", "был", "была", "было", "были"),
        *("мог", "могу", "могут", "хотят", "бегут", "буду", "будут", "придется", "придутся"),
        *("идти", "войти", "прийти", "найти", "помочь"),
        *("хотите", "хватит", "много", "интересует", "позвольте", "починили", "взяла", "взяли"),
        *("принес", "принесла", "принесли", "привез", "привезла", "привезли"),
        *("помог", "помогла", "помогли", "смог", "смогла", "смогли", "смогу", "смогут"),
    )
)
# Forms of address («Извините, вы не подскажете…?») and nouns that pass the dictionary test.
NOT_PREDICATES: frozenset[str] = frozenset(
    (
        *("извините", "простите", "дело", "дел", "тело", "мыло", "мыл", "опять", "пять"),
        *("село", "печать", "отдел", "раздел", "предел"),
    )
)
_PAST = ("л", "ла", "ло", "ли")  # the dictionary often lacks «-ло», so it is not required
_STEMS = ("шел", "шла", "шло", "шли", "шлось", "йти", "нести", "везти", "вести")
# «Идёт дождь?» asks about the rain: the verb says nothing by itself
_WEATHER = frozenset(("дождь", "дождик", "дожди", "ливень", "снег", "снегопад", "град"))
_FALLING = frozenset(("идет", "идут", "шел", "шли", "пошел", "пошли", "льет", "валит"))
# «Вы давно ждёте?» asks how long, not whether: the adverb before the verb takes the rise
_ADVERBS = frozenset(("давно", "долго", "часто", "редко", "далеко", "хорошо", "плохо"))
# the same right before the verb only: «Ты точно выключил?», «Он опять опоздал?»
_EMPHASIS = frozenset(("точно", "действительно", "обязательно", "снова", "опять"))
# and right after it: «Вы живёте далеко?», «Он приходит поздно?»
_MANNER = frozenset(
    (
        *("далеко", "недалеко", "близко", "часто", "редко", "долго", "рано", "поздно"),
        *("хорошо", "плохо", "быстро"),
    )
)
_NO_RULE = "неужели"  # rises on itself, the plan is left alone


def is_predicate(word: str, lexicon: Container[str]) -> bool:
    """Is ``word`` (lowercase, «ё» written as «е») a finite verb, an infinitive or a predicate."""
    if word in PREDICATES:
        return True
    if word in NOT_PREDICATES or len(word) < 3:
        return False
    if word.endswith(_STEMS):
        return True
    for suffix in ("ся", "сь"):
        if word.endswith(suffix) and len(word) > 5:
            stem = word[: -len(suffix)]
            return _is_verb(stem, lexicon, ("ся", "сь", "")) or stem in PREDICATES
    return _is_verb(word, lexicon, ("",))


def _is_verb(word: str, lexicon: Container[str], suffixes: Sequence[str]) -> bool:
    def known(form: str) -> bool:
        return any(form + suffix in lexicon for suffix in suffixes)

    for end in _PAST:
        if word.endswith(end):
            stem = word[: -len(end)]
            if stem and all(known(stem + other) for other in _PAST if other not in (end, "ло")):
                return True
    for vowel in "еи":
        second = vowel + "шь"
        if word.endswith(second):
            return len(word) > 4
        for end in (vowel + "т", vowel + "м", vowel + "те"):
            if word.endswith(end) and known(word[: -len(end)] + second):
                return True
    for end, second in (("ут", "ешь"), ("ют", "ешь"), ("ат", "ишь"), ("ят", "ишь")):
        if word.endswith(end) and known(word[:-2] + second):
            return True
    if word[-1] in "ую" and known(word[:-1] + "ешь"):
        return True
    if word.endswith("ть") and len(word) > 4:
        return known(word[:-2] + "л") and known(word[:-2] + "ли")
    return False


def question_focus(words: Sequence[tuple[str, bool]]) -> int:
    """Index of the word a question asks about, -1 — there is none (a question with a question
    word, «неужели»).

    ``words`` — phonetic words of the last sentence, lowercase, clitics separated by a space
    («успеет ли»), each with a flag "right after a comma".
    """
    from .context import lite_lexicon
    from .language import WH_CONJUNCTIONS, WH_WORDS

    parts = [word.replace("ё", "е").split() for word, _ in words]
    if not parts or any(_NO_RULE in part for part in parts):
        return -1
    focus = -1
    for particle in ("ли", "или"):
        for index, part in enumerate(parts):
            if focus < 0 and particle in part and index + part.index(particle) > 0:
                focus = index if part[0] != particle else index - 1
    if focus < 0:
        lexicon = lite_lexicon()
        focus = len(parts) - 1
        for index, part in enumerate(parts):
            maybe = "может" in part and parts[index + 1 : index + 2] == [["быть"]]
            if not maybe and any(is_predicate(word, lexicon) for word in part):
                asked = (i for i in range(index) if _ADVERBS.intersection(parts[i]))
                focus = next(asked, index)
                if focus == index > 0 and _EMPHASIS.intersection(parts[index - 1]):
                    focus -= 1
                after = parts[index + 1] if index + 1 < len(parts) else []
                rain = part[-1] in _FALLING and _WEATHER.intersection(after)
                if focus == index and (rain or _MANNER.intersection(after)):
                    focus += 1
                break
    comma = False  # a comma between the focus and the word
    for index, (part, (_, after_comma)) in enumerate(zip(parts, words, strict=True)):
        comma = comma or (index > focus and after_comma)
        wh = any(
            (word in WH_WORDS and word != "разве") or (word in WH_CONJUNCTIONS and not after_comma)
            for word in part
        )
        if wh and not comma:
            return -1
    return focus
