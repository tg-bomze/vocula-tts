"""Builders of numerals shared by related languages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from .text import compose

Cardinal = Callable[[int], str]


def turkic(
    ones: Sequence[str], tens: Sequence[str], hundred: str, scales: tuple[str, str, str, str]
) -> Cardinal:
    """Cardinals of Turkic languages; ``scales`` — thousand, million, billion, trillion. One is
    not said before a hundred and a thousand."""
    thousand, million, billion, trillion = scales

    def below_thousand(number: int) -> str:
        hundreds, rest = divmod(number, 100)
        parts = [hundred if hundreds == 1 else f"{ones[hundreds]} {hundred}"] if hundreds else []
        if rest >= 10:
            parts.append(tens[rest // 10])
        if rest % 10:
            parts.append(ones[rest % 10])
        return " ".join(parts)

    def cardinal(number: int) -> str:
        if number == 0:
            return ones[0]
        return compose(
            number,
            [
                (10**12, lambda count: f"{cardinal(count)} {trillion}"),
                (10**9, lambda count: f"{below_thousand(count)} {billion}"),
                (10**6, lambda count: f"{below_thousand(count)} {million}"),
                (1000, lambda c: thousand if c == 1 else f"{below_thousand(c)} {thousand}"),
            ],
            below_thousand,
        )

    return cardinal


def east_slavic_form(count: int, one: str, few: str, many: str) -> str:
    """The noun form after a number: 21 — ``one``, 22 — ``few``, 25 and 11 — ``many``."""
    if count % 10 == 1 and count % 100 != 11:
        return one
    return few if 2 <= count % 10 <= 4 and not 12 <= count % 100 <= 14 else many


def east_slavic(
    ones: Sequence[str],
    feminine: Mapping[int, str],
    teens: Sequence[str],
    tens: Sequence[str],
    hundreds: Sequence[str],
    scales: Sequence[tuple[str, str, str]],
) -> Cardinal:
    """Cardinals of Ukrainian and Belarusian; ``scales`` — forms of thousand (feminine), million,
    billion, trillion."""

    def below_thousand(number: int, female: bool = False) -> str:
        parts = [hundreds[number // 100]] if number >= 100 else []
        rest = number % 100
        if 10 <= rest < 20:
            parts.append(teens[rest - 10])
        else:
            if rest >= 20:
                parts.append(tens[rest // 10])
            if rest % 10:
                parts.append(
                    feminine.get(rest % 10, ones[rest % 10]) if female else ones[rest % 10]
                )
        return " ".join(parts)

    def scale(index: int) -> Cardinal:
        female = index == 0

        def words(count: int) -> str:
            head = "" if count == 1 and female else below_thousand(count, female)
            return f"{head} {east_slavic_form(count, *scales[index])}".strip()

        return words

    def cardinal(number: int) -> str:
        if number == 0:
            return ones[0]
        return compose(
            number,
            [(10**12, scale(3)), (10**9, scale(2)), (10**6, scale(1)), (1000, scale(0))],
            below_thousand,
        )

    return cardinal
