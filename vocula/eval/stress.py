"""Stress accuracy: from audio (CTC scoring of hypotheses) and from text (accentor choice)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data.align import Recognizer
from ..frontend import stressed_text
from ..symbols import PHONOLOGIES, SPEECH_IDS, SYMBOLS
from ..types import Utterance

FloatArray = NDArray[np.float32]
Marked = tuple[str, tuple[int, ...]]  # word letters (ё → е) and stressed vowel positions

_VOWELS = frozenset("".join(item.vowel_letters for item in PHONOLOGIES))

# --------------------------------------------------------------------------------------------
# stress-marked text
# --------------------------------------------------------------------------------------------


def strip_marks(text: str) -> str:
    """Remove "+": text where the system has to place stress ("ё" stays)."""
    return text.replace("+", "")


def canonical(word: str) -> Marked:
    """Marked word → (letters without "+", stressed vowel positions). "ё" is always stressed."""
    letters: list[str] = []
    marks: list[int] = []
    pending = False
    for char in word.lower():
        if char == "+":
            pending = True
            continue
        if not char.isalpha():
            continue
        if char == "ё" or (pending and char in _VOWELS):
            marks.append(len(letters))
        pending = False
        letters.append("е" if char == "ё" else char)
    return "".join(letters), tuple(marks)


def marked_words(text: str) -> list[Marked]:
    """Whitespace-separated words of the text in canonical form (tokens without letters are
    skipped)."""
    words = (canonical(token) for token in text.split())
    return [word for word in words if word[0]]


def vowel_count(letters: str) -> int:
    return sum(char in _VOWELS for char in letters)


def compare_marks(gold: str, predicted: str) -> list[tuple[str, bool]] | None:
    """Word-by-word stress comparison: ``[(word, matched)]`` for words with >= 2 vowels that
    carry a mark in the reference. ``None`` if the texts' words differ."""
    left, right = marked_words(gold), marked_words(predicted)
    if [word for word, _ in left] != [word for word, _ in right]:
        return None
    return [
        (word, marks == other)
        for (word, marks), (_, other) in zip(left, right, strict=True)
        if marks and vowel_count(word) >= 2
    ]


def predicted_text(utt: Utterance, probs: NDArray[np.floating[Any]]) -> str:
    """Accentor choice (argmax over each word's hypotheses) → text with "+"."""
    choice = [
        int(np.argmax(probs[w, :count])) if count > 0 else 0
        for w, count in enumerate(utt.n_cand.tolist())
    ]
    return stressed_text(utt, choice)


def text_accuracy(pairs: Iterable[tuple[str, str]], max_errors: int = 50) -> dict[str, Any]:
    """Text accuracy over pairs (reference stress-marked text, predicted text).

    ``accuracy``: share of words with correct stress; ``n``: words counted; ``skipped``:
    sentences whose words could not be matched; ``errors``: the first errors for inspection.
    """
    right = total = skipped = 0
    errors: list[dict[str, str]] = []
    for gold, predicted in pairs:
        rows = compare_marks(gold, predicted)
        if rows is None:
            skipped += 1
            continue
        total += len(rows)
        right += sum(ok for _, ok in rows)
        if not all(ok for _, ok in rows) and len(errors) < max_errors:
            wrong = ", ".join(word for word, ok in rows if not ok)
            errors.append({"gold": gold, "predicted": predicted, "words": wrong})
    accuracy = right / total if total else float("nan")
    return {"accuracy": accuracy, "n": total, "skipped": skipped, "errors": errors}


# --------------------------------------------------------------------------------------------
# CTC scoring of hypotheses
# --------------------------------------------------------------------------------------------


def ctc_scores(
    log_probs: NDArray[np.floating[Any]], sequences: Sequence[Sequence[int]], blank: int = 0
) -> NDArray[np.float64]:
    """Log score of the best CTC path for each label sequence (all at once).

    Same transitions as ``vocula.data.align.ctc_viterbi``, but without backtracking and batched
    over hypotheses. Sequences may differ in length; ``-inf`` means the audio is shorter than
    the labels.
    """
    count = len(sequences)
    lengths = np.array([len(seq) for seq in sequences], dtype=np.int64)
    if count == 0 or (lengths < 1).any():
        raise ValueError("at least one non-empty label sequence is required")
    states = 2 * int(lengths.max()) + 1
    extended = np.full((count, states), blank, dtype=np.int64)
    for row, seq in enumerate(sequences):
        extended[row, 1 : 2 * len(seq) + 1 : 2] = np.asarray(seq, dtype=np.int64)
    skip = np.zeros((count, states), dtype=bool)
    skip[:, 3::2] = extended[:, 3::2] != extended[:, 1:-2:2]  # skip blank only if labels differ
    table = np.asarray(log_probs, dtype=np.float64)
    score = np.full((count, states), -np.inf)
    score[:, :2] = table[0][extended[:, :2]]
    edge = np.full((count, 2), -np.inf)
    for t in range(1, table.shape[0]):
        one = np.concatenate((edge[:, :1], score[:, :-1]), axis=1)
        two = np.where(skip, np.concatenate((edge, score[:, :-2]), axis=1), -np.inf)
        score = np.maximum(np.maximum(score, one), two) + table[t][extended]
    # states past the end of a shorter sequence never lead back and are not part of the answer
    rows = np.arange(count)
    return np.maximum(score[rows, 2 * lengths], score[rows, 2 * lengths - 1])


@dataclass(frozen=True)
class WordScore:
    """Verdict for one word of a sentence."""

    word: int  # phonetic word index
    target: str  # reference reading («зам+ок»)
    chosen: str  # reading that won on the audio
    decidable: bool  # hypotheses differ in recognizer labels and the audio was long enough
    correct: bool  # audio matched the reference (among decidable words)
    margin: float  # reference score minus the best other one (nats; < 0 is an error)


def _labels(recognizer: Recognizer, ids: NDArray[np.int64]) -> tuple[int, ...]:
    speech = [int(t) for t in ids if int(t) in SPEECH_IDS]
    return tuple(label for t in speech for label in recognizer.labels(SYMBOLS[t]))


def score_utterance(
    recognizer: Recognizer,
    utt: Utterance,
    wave: FloatArray | None,
    sample_rate: int,
    *,
    words: Sequence[int] | None = None,
    log_probs: NDArray[np.floating[Any]] | None = None,
) -> list[WordScore]:
    """Score from audio the stress of every word in the sentence that has a known mark and a
    choice.

    ``utt`` is the reference: ``encode(stress-marked text, stressed=True)``; the audio may be
    synthesized from any text with the same words. ``words`` restricts scoring to these words.
    ``log_probs``: precomputed emissions, if the recognizer ran in a batch.
    """
    wanted = range(utt.n_words) if words is None else words
    todo = [w for w in wanted if int(utt.n_cand[w]) >= 2 and int(utt.label[w]) >= 0]
    if not todo:
        return []
    if log_probs is None:
        if wave is None:
            raise ValueError("audio or precomputed emissions are required")
        log_probs = recognizer.log_probs([np.asarray(wave, dtype=np.float32)], sample_rate)[0]

    per_word: dict[int, list[tuple[int, ...]]] = {}
    for w in todo:
        inside = utt.word == w
        variants: list[tuple[int, ...]] = []
        for k in range(int(utt.n_cand[w])):
            ids = utt.ids.copy()
            ids[inside] = utt.var_ids[inside, k]
            variants.append(_labels(recognizer, ids))
        per_word[w] = variants
    unique = sorted({seq for variants in per_word.values() for seq in variants})
    value = dict(zip(unique, ctc_scores(log_probs, unique, recognizer.blank).tolist(), strict=True))

    out: list[WordScore] = []
    for w, variants in per_word.items():
        label = int(utt.label[w])
        scores = np.array([value[seq] for seq in variants])
        best = int(scores.argmax())
        others = [value[seq] for seq in variants if seq != variants[label]]
        decidable = bool(others) and bool(np.isfinite(scores.max()))
        margin = float(scores[label] - max(others)) if decidable else float("nan")
        out.append(
            WordScore(
                word=w,
                target=utt.cand_text[w][label],
                chosen=utt.cand_text[w][best],
                decidable=decidable,
                correct=decidable and variants[best] == variants[label],
                margin=margin,
            )
        )
    return out


def summarize(scores: Iterable[WordScore], max_errors: int = 50) -> dict[str, Any]:
    """Summary: ``accuracy`` among decidable words, ``n``: their count, ``undecidable``: words
    the audio cannot tell apart, ``errors``: the first errors."""
    rows = list(scores)
    decided = [row for row in rows if row.decidable]
    wrong = [asdict(row) for row in decided if not row.correct]
    return {
        "accuracy": sum(row.correct for row in decided) / len(decided) if decided else float("nan"),
        "n": len(decided),
        "undecidable": len(rows) - len(decided),
        "errors": wrong[:max_errors],
    }


def score_batch(
    recognizer: Recognizer,
    items: Sequence[tuple[Utterance, FloatArray, Sequence[int] | None]],
    sample_rate: int,
    batch_size: int = 8,
) -> list[WordScore]:
    """Score many sentences: ``(reference, audio, words | None)``; emissions run in batches."""
    out: list[WordScore] = []
    for start in range(0, len(items), batch_size):
        part = items[start : start + batch_size]
        waves = [np.asarray(wave, dtype=np.float32) for _, wave, _ in part]
        tables = recognizer.log_probs(waves, sample_rate)
        for (utt, _, words), table in zip(part, tables, strict=True):
            out.extend(
                score_utterance(recognizer, utt, None, sample_rate, words=words, log_probs=table)
            )
    return out


def audio_accuracy(
    recognizer: Recognizer,
    items: Sequence[tuple[Utterance, FloatArray]],
    sample_rate: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Stress accuracy from audio for (reference, wave) pairs ("with +" and "without +"
    modes)."""
    full = [(utt, wave, None) for utt, wave in items]
    return summarize(score_batch(recognizer, full, sample_rate, batch_size))


# --------------------------------------------------------------------------------------------
# obedience: wrong stress marks
# --------------------------------------------------------------------------------------------


def wrong_marks(utt: Utterance, rng: np.random.Generator) -> tuple[str, int, str] | None:
    """Put a deliberately wrong stress on one word of the sentence.

    Returns ``(stress-marked text, word index, wrong reading)``, or ``None`` if the sentence
    has no word where another hypothesis changes the tokens (otherwise the swap is inaudible).
    One word per sentence, so the rest of the context stays natural.
    """
    options: list[tuple[int, int]] = []
    for w in range(utt.n_words):
        label = int(utt.label[w])
        if label < 0 or int(utt.n_cand[w]) < 2:
            continue
        inside = utt.word == w
        options.extend(
            (w, k)
            for k in range(int(utt.n_cand[w]))
            if k != label and (utt.var_ids[inside, k] != utt.var_ids[inside, label]).any()
        )
    if not options:
        return None
    w, k = options[int(rng.integers(len(options)))]
    choice = [max(int(label), 0) for label in utt.label]
    choice[w] = k
    return stressed_text(utt, choice), w, utt.cand_text[w][k]


def obedience_items(
    utts: Sequence[Utterance], encode_marked: Callable[[str], Utterance], seed: int = 0
) -> list[tuple[Utterance, int]]:
    """Sentences with one wrong mark: ``[(sentence with the wrong marks, word index)]``.

    ``encode_marked(text) -> Utterance`` encodes stress-marked text (``stressed=True``).
    A sentence is skipped if, after re-encoding, the wrong mark did not become the word's mark.
    """
    rng = np.random.default_rng(seed)
    out: list[tuple[Utterance, int]] = []
    for utt in utts:
        made = wrong_marks(utt, rng)
        if made is None:
            continue
        text, w, reading = made
        wrong = encode_marked(text)
        label = int(wrong.label[w]) if w < wrong.n_words else -1
        if wrong.n_words == utt.n_words and label >= 0 and wrong.cand_text[w][label] == reading:
            out.append((wrong, w))
    return out


def obedience(
    recognizer: Recognizer,
    items: Sequence[tuple[Utterance, FloatArray, int]],
    sample_rate: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Obedience: share of wrongly marked words where the audio carries exactly that mark.

    ``items``: ``(sentence with the wrong marks, its synthesis, index of the swapped word)``.
    """
    only = [(utt, wave, [w]) for utt, wave, w in items]
    return summarize(score_batch(recognizer, only, sample_rate, batch_size))
