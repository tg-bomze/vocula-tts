"""The word that carries the tone of a question (``model.question_focus``, ``question_word``)."""

from __future__ import annotations

from ..symbols import PUNCT_TO_CLASS, SENT_TYPES
from ..types import Utterance
from . import languages as _languages

_WH = SENT_TYPES.index("wh_question")
_QUESTIONS = (SENT_TYPES.index("yn_question"), _WH)
_COMMA = PUNCT_TO_CLASS[","]
_TERMINAL = frozenset(PUNCT_TO_CLASS[mark] for mark in ".?!…")


def question_focus(utt: Utterance) -> int:
    """Index of the phonetic word the final question of ``utt`` asks about, -1 — none.

    The rule belongs to the language (``Language.question_focus``); a language without one and a
    sentence that mixes languages give -1.
    """
    return max(question_mark(utt), -1)


def question_mark(utt: Utterance) -> int:
    """``batch["focus"]`` of a phrase: ``question_focus``, or ``-2 - i`` when the final question
    has no such word and its first question word is the phonetic word ``i``."""
    if utt.sent_type not in _QUESTIONS:
        return -1
    sentence: list[tuple[int, bool]] = []
    spoken: set[int] = set()
    previous, marked = -1, False
    marks, words, langs = utt.punct_prev.tolist(), utt.word.tolist(), utt.langs.tolist()
    for symbol, word, mark, lang in zip(utt.symbols, words, marks, langs, strict=True):
        if word < 0:
            marked = marked or symbol in PUNCT_TO_CLASS
            continue
        if word != previous:
            if marked and mark in _TERMINAL:
                sentence, spoken = [], set()
            sentence.append((word, marked and mark == _COMMA))
            previous, marked = word, False
        spoken.add(lang)
    if len(spoken) != 1:
        return -1
    spec = _languages.by_id(spoken.pop())
    if spec.question_focus is None:
        return -1
    found = spec.question_focus([(utt.words[word], comma) for word, comma in sentence])
    if found >= 0:
        return sentence[found][0]
    if utt.sent_type == _WH:
        for index, after_comma in sentence:
            for word in utt.words[index].replace("ё", "е").split():  # as the lists spell it
                if spec.is_wh(word) or (word in spec.wh_conjunctions and not after_comma):
                    return -2 - index
    return -1
