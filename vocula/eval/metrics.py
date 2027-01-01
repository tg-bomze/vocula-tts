"""Accuracy of homographs, by the accentor's text and by audio."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data.align import Recognizer
from ..types import Utterance
from .stress import canonical, marked_words, score_utterance, summarize

FloatArray = NDArray[np.float32]


def homograph_word(utt: Utterance, target: str) -> int | None:
    """Index of the phrase word whose reference reading is ``target`` («в+ырезать»); ``None`` if
    there is none."""
    wanted = canonical(target)
    for w in range(utt.n_words):
        label = int(utt.label[w])
        if label >= 0 and int(utt.n_cand[w]) > 0 and canonical(utt.cand_text[w][label]) == wanted:
            return w
    return None


def homograph_audio(
    recognizer: Recognizer,
    items: Sequence[tuple[Utterance, FloatArray, str]],
    sample_rate: int,
) -> dict[str, Any]:
    """Homographs by audio: ``(marked reference, waveform, target reading)`` → accuracy on the
    target word (``stress.summarize`` summary) and ``missing``, phrases without the target
    word."""
    scores = []
    missing = 0
    for utt, wave, target in items:
        w = homograph_word(utt, target)
        if w is None:
            missing += 1
            continue
        scores.extend(score_utterance(recognizer, utt, wave, sample_rate, words=[w]))
    return {**summarize(scores), "missing": missing}


def homograph_text(items: Iterable[tuple[str, str, str]], max_errors: int = 50) -> dict[str, Any]:
    """Homographs by text: ``(reference stress-marked text, predicted, target reading)``.

    The target word is looked up in the reference, the prediction is taken at the same position.
    ``missing`` counts phrases where the word was not found or the texts did not align.
    """
    right = total = missing = 0
    errors: list[dict[str, str]] = []
    for gold, predicted, target in items:
        left, other = marked_words(gold), marked_words(predicted)
        wanted = canonical(target)
        if wanted not in left or [w for w, _ in left] != [w for w, _ in other]:
            missing += 1
            continue
        total += 1
        if other[left.index(wanted)] == wanted:
            right += 1
        elif len(errors) < max_errors:
            errors.append({"gold": gold, "predicted": predicted, "target": target})
    accuracy = right / total if total else float("nan")
    return {"accuracy": accuracy, "n": total, "missing": missing, "errors": errors}
