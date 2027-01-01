"""The whole phrase: "words/mark" pieces, token sequence assembly, text splitting."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .errors import NothingToPronounce
from .inventory import BOS, EOS, PHONE_IDS, PHONE_SET, PUNCTUATION, SP, SYMBOL_TO_ID, UNK
from .text import clean

Word = list[tuple[str, int]]
Piece = tuple[bool, "str | list[Word]"]

_MARKS = "".join(re.escape(mark) for mark in PUNCTUATION)
# text token: one inventory mark, or a word up to a space/mark
TOKEN = re.compile(rf"[{_MARKS}]|[^\s{_MARKS}]+")

_FINAL = frozenset(".!?")
_PAUSE = frozenset(",;:—")
_BREAK = _FINAL | _PAUSE
_BRACKETING = frozenset("()—")
_QUOTE = '"'


@dataclass(frozen=True)
class PhoneSequence:
    """Phrase tokens: symbols, their ids, stress on each, phonemes outside the inventory."""

    symbols: tuple[str, ...]
    ids: tuple[int, ...]
    stress: tuple[int, ...]
    unknown: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.ids)


class _Builder:
    """Phrase token accumulator with the pause placement rules."""

    def __init__(self) -> None:
        self.symbols: list[str] = [BOS]
        self.levels: list[int] = [0]
        self.unknown: list[str] = []
        self.spoke = False

    def _push(self, symbol: str, level: int = 0) -> None:
        self.symbols.append(symbol)
        self.levels.append(level)

    def _visible(self) -> str:
        """Last symbol, ignoring quotes."""
        return next((s for s in reversed(self.symbols) if s != _QUOTE), BOS)

    def _drop_tail(self, marks: frozenset[str]) -> None:
        while len(self.symbols) > 1 and self.symbols[-1] in marks:
            self.symbols.pop()
            self.levels.pop()

    def words(self, words: Iterable[Word]) -> None:
        for word in words:
            if not word:
                continue
            if self.symbols[-1] == UNK or self.symbols[-1] in PHONE_SET:
                self._push(SP)
            for phone, level in word:
                if phone not in PHONE_SET:
                    self.unknown.append(phone)
                    phone = UNK
                self._push(phone, level)
            self.spoke = True

    def _spoken_as(self, mark: str, speech_ahead: bool, exclaim_ahead: bool) -> str | None:
        """Which mark ``mark`` is spoken as at this point of the phrase (``None`` — none)."""
        if mark == "'":
            return None
        inside = self.spoke and speech_ahead and self._visible() not in _BREAK
        if mark in _BRACKETING or (mark in _FINAL and speech_ahead):
            return "," if inside else None
        if mark == "…":
            if speech_ahead:
                return "," if inside else None
            return None if exclaim_ahead else "."
        return mark

    def mark(self, mark: str, speech_ahead: bool, exclaim_ahead: bool) -> None:
        token = self._spoken_as(mark, speech_ahead, exclaim_ahead)
        if token is None:
            return
        if token in _PAUSE:
            if not self.spoke:
                return
            if token != "," and self.symbols[-1] == ",":
                self._drop_tail(frozenset(","))
            if self._visible() in _BREAK:
                return
        elif token in _FINAL:
            self._drop_tail(_PAUSE)
            if self._visible() in _FINAL:
                return
        if self.symbols[-1] != token:
            self._push(token)

    def finish(self) -> PhoneSequence:
        self._push(EOS)
        if not any(s == UNK or s in PHONE_SET for s in self.symbols):
            raise NothingToPronounce("nothing to pronounce in the phrase")
        return PhoneSequence(
            symbols=tuple(self.symbols),
            ids=tuple(SYMBOL_TO_ID[s] for s in self.symbols),
            stress=tuple(self.levels),
            unknown=tuple(self.unknown),
        )


def _has_speech(piece: Piece) -> bool:
    is_mark, value = piece
    return not is_mark and any(word for word in value)


def tokenize(pieces: Sequence[Piece]) -> PhoneSequence:
    """Phrase pieces → ``<bos>``, phonemes, ``<sp>`` between words, pause marks, ``<eos>``."""
    count = len(pieces)
    # for each position: whether speech follows and whether "!"/"?" follows
    speech_after = [False] * count
    exclaim_after = [False] * count
    speech = exclaim = False
    for index in range(count - 1, -1, -1):
        speech_after[index], exclaim_after[index] = speech, exclaim
        is_mark, value = pieces[index]
        speech = speech or _has_speech(pieces[index])
        exclaim = exclaim or (is_mark and value in ("!", "?"))
    builder = _Builder()
    for index, (is_mark, value) in enumerate(pieces):
        if is_mark:
            assert isinstance(value, str)
            builder.mark(value, speech_after[index], exclaim_after[index])
        else:
            assert not isinstance(value, str)
            builder.words(value)
    return builder.finish()


PhrasePhones = Callable[[Sequence[str]], list[Word]]


def pieces_of(text: str, phrase_phones: PhrasePhones) -> list[Piece]:
    """Stress-marked text → phrase pieces (words between marks go to ``phrase_phones``)."""
    out: list[Piece] = []
    pending: list[str] = []

    def close_words() -> None:
        if pending:
            words = [word for word in phrase_phones(pending) if word]
            if words:
                out.append((False, words))
            pending.clear()

    for token in TOKEN.findall(text):
        if token in PUNCTUATION:
            close_words()
            out.append((True, token))
        else:
            pending.append(token)
    close_words()
    return out


def is_phone(token_ids: Iterable[int]) -> list[bool]:
    """For each id: whether it is a sounding phoneme (``<unk>`` counts as a phoneme too)."""
    return [int(token) in PHONE_IDS for token in token_ids]


def encode_marked(text: str, phrase_phones: PhrasePhones) -> PhoneSequence:
    """Text with "+" stress marks → tokens (no normalization, no stress guessing)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty text")
    return tokenize(pieces_of(clean(text), phrase_phones))


# --- text splitting ----------------------------------------------------------------------

WHITESPACE = re.compile(r"[\s\ufeff]+")
# sentence boundary: whitespace after a final mark (and maybe a closing quote), followed by an
# upper-case letter or digit (possibly after an opening quote and "+")
_SENTENCE_GAP = re.compile(
    r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]»“]))\s+(?=["'(\[«„]?\+?[A-ZА-ЯЁ0-9])"""
)
_SHORTENED = (
    "тыс",
    "млн",
    "млрд",
    "руб",
    "коп",
    "долл",
    "ул",
    "пр",
    "просп",
    "пер",
    "наб",
    "пл",
    "обл",
    "кв",
    "корп",
    "стр",
    "рис",
    "табл",
    "см",
    "ср",
    "напр",
    "проф",
    "акад",
    "доц",
    "им",
    "св",
    "гр",
    "тел",
    "др",
)
_SHORTENED_PAIRS = ("т\\.\\s?е", "т\\.\\s?д", "т\\.\\s?п", "т\\.\\s?к", "т\\.\\s?н")
_SHORTENED_LETTERS = "гдптчрвсн"
# a trailing period does not end the sentence: an abbreviation, «т. е.» and the like, or an initial
ABBREVIATION_END = re.compile(
    "(?:(?i:\\b(?:"
    + "|".join((*_SHORTENED, *_SHORTENED_PAIRS, *_SHORTENED_LETTERS))
    + "))|\\b[A-ZА-ЯЁ])\\.$"
)
_CLAUSE_GAP = re.compile(r"(?<=[,;:—])\s+")
# an abbreviation at the end of a sentence head is shorter than this
_TAIL = 32
_CLOSERS = "\"'”’)]»"


def split_sentences(
    text: str,
    gap: re.Pattern[str] = _SENTENCE_GAP,
    also: re.Pattern[str] | None = None,
    before_number: re.Pattern[str] | None = None,
) -> list[str]:
    """Text → sentences at ``gap`` boundaries; never breaks after abbreviations and initials
    (``also`` — extra abbreviations: a pattern matching the end of a sentence head;
    ``before_number`` — those that count only when a digit follows)."""
    flat = WHITESPACE.sub(" ", text).strip()
    out: list[str] = []
    start = 0
    for found in gap.finditer(flat):
        end = found.start()
        tail = flat[max(start, end - _TAIL) : end].replace("+", "")
        if ABBREVIATION_END.search(tail) or (also and also.search(tail)):
            continue
        digit = flat[found.end() : found.end() + 1].isdigit()
        if digit and before_number and before_number.search(tail):
            continue
        out.append(flat[start:end])
        start = found.end()
    out.append(flat[start:])
    return [part for part in out if any(char.isalnum() for char in part)]


def ensure_terminal_punctuation(text: str) -> str:
    """Append a period if the text does not end with a final or pause mark."""
    end = len(text)
    while end and (text[end - 1].isspace() or text[end - 1] == "\ufeff"):
        end -= 1
    body = text[:end]
    if not body:
        return text
    tail = WHITESPACE.split(body)[-1]
    if any(char.isalnum() for char in tail):
        done = tail.rstrip(_CLOSERS)[-1:] in tuple(".!?…,;:")
    else:
        done = any(char in ".!?…" for char in tail) or tail in (",", ";", ":")
    return text if done else body + "."


def split_clause(text: str) -> list[str]:
    """Overly long sentence → parts at pause marks, otherwise halves by words."""
    parts = _CLAUSE_GAP.split(text)
    if len(parts) > 1:
        return parts
    words = text.split(" ")
    if len(words) < 2:
        return []
    middle = (len(words) + 1) // 2
    return [" ".join(words[:middle]), " ".join(words[middle:])]
