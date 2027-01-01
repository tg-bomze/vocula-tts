"""Training phrases of a homograph model."""

from __future__ import annotations

import hashlib
import importlib
import json
import multiprocessing
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from .runtime import MAX_CHARS, stress_index

MIN_CHARS = 12
MAX_CANDIDATES = 8  # readings or vowels in one group
MAX_KNOWN = 8  # single-reading words used per phrase
ACUTE = "\u0301"
Row = dict[str, Any]


def language(code: str) -> Any:
    """The registered language ``code`` with its ``stress_readings`` hook and dictionary."""
    from ..frontend import languages

    spec = languages.get(code)
    if spec.stress_readings is None:
        raise ValueError(f"language {code!r} has no stress_readings: no homograph data")
    languages.ensure_dictionary(code)
    return spec


def unmark(text: str) -> tuple[str, dict[int, int]]:
    """Stress-marked text → plain text and ``{index of a stressed letter: 1}`` positions in it.
    "+" stands before the stressed vowel, U+0301 after it."""
    out: list[str] = []
    stressed: dict[int, int] = {}
    pending = False
    for char in text:
        if char == "+":
            pending = True
            continue
        if char == ACUTE:
            if out:
                stressed[len(out) - 1] = 1
            continue
        if pending:
            stressed[len(out)] = 1
            pending = False
        out.append(char)
    return "".join(out), stressed


def analyse(
    sentence: str, readings: Callable[[str], list[tuple[int, int, tuple[str, ...]]]],
    marks: dict[int, int] | None = None,
) -> Row | None:  # fmt: skip
    """A sentence → a phrase row; ``None`` without homographs. ``marks`` — stressed letters of
    a marked sentence: a homograph whose mark matches one of its readings gets that one-hot
    target, a marked homograph that matches none is dropped."""
    homographs: list[list[Any]] = []
    known: list[int] = []
    for start, end, options in readings(sentence):
        positions = list(dict.fromkeys(start + stress_index(r) for r in options))
        if len(positions) == 1:
            known.append(positions[0])
            continue
        if len(positions) > MAX_CANDIDATES:
            continue
        probs = None
        if marks is not None:
            hits = [p for p in positions if p in marks]
            if any(start <= p < end for p in marks) and len(hits) != 1:
                continue
            if hits:
                probs = [float(p == hits[0]) for p in positions]
        homographs.append([start, end, positions, probs])
    if not homographs:
        return None
    return {"text": sentence, "homographs": homographs, "known": known}


def sentences(texts: Iterable[str]) -> Iterator[str]:
    """Texts → sentences of ``MIN_CHARS``–``MAX_CHARS`` characters with a letter."""
    from ..frontend.language import split_sentences

    for text in texts:
        for sentence in split_sentences(text):
            sentence = sentence.strip()
            if MIN_CHARS <= len(sentence) <= MAX_CHARS and any(c.isalpha() for c in sentence):
                yield sentence


# --- corpus reading -----------------------------------------------------------------------------


def read_texts(paths: Sequence[str | Path], column: str = "text") -> Iterator[str]:
    """Texts of parquet files (column ``column``), jsonl (field ``column``) or plain text files
    (one text per line)."""
    for raw in paths:
        path = Path(raw)
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(columns=[column], batch_size=256):
                yield from (t for t in batch.column(0).to_pylist() if t)
        elif path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    value = json.loads(line).get(column)
                    if value:
                        yield str(value)
        else:
            with path.open(encoding="utf-8") as handle:
                yield from (line.strip() for line in handle if line.strip())


_WORKER: dict[str, Any] = {}


def _init(code: str, marked: bool) -> None:
    _WORKER["readings"] = language(code).stress_readings
    _WORKER["marked"] = marked


def _work(texts: list[str]) -> list[Row]:
    readings, marked = _WORKER["readings"], _WORKER["marked"]
    out: list[Row] = []
    if marked:
        for text in texts:
            for sentence in sentences([text]):
                plain, marks = unmark(sentence)
                row = analyse(plain, readings, marks)
                if row is not None:
                    out.append(row)
        return out
    for sentence in sentences(texts):
        row = analyse(sentence, readings)
        if row is not None:
            out.append(row)
    return out


def _chunks(texts: Iterable[str], size: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    for text in texts:
        chunk.append(text)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _digest(sentence: str) -> bytes:
    return hashlib.blake2b(sentence.lower().encode(), digest_size=12).digest()


def collect(
    code: str,
    texts: Iterable[str],
    out: str | Path,
    *,
    marked: bool = False,
    per_word: int = 3000,
    limit: int = 0,
    workers: int = 8,
    exclude: Iterable[str] = (),
    log: Callable[[str], None] = print,
) -> int:
    """Write the phrases of ``texts`` in language ``code`` to jsonl ``out``; returns the count.
    Repeated sentences and ``exclude`` (evaluation sentences, marked or not) are skipped; a
    sentence whose homographs all reached ``per_word`` examples (by spelling) is skipped too, so
    frequent homographs do not crowd out the rest."""
    language(code).stress_readings("")  # load the dictionaries before the processes fork
    seen = {_digest(unmark(sentence)[0]) for sentence in sentences(exclude)}
    counts: Counter[str] = Counter()
    kept = total = 0
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("fork" if hasattr(__import__("os"), "fork") else None)
    with (
        context.Pool(workers, initializer=_init, initargs=(code, marked)) as pool,
        path.open("w", encoding="utf-8") as handle,
    ):
        for rows in pool.imap(_work, _chunks(texts, 200), chunksize=1):
            for row in rows:
                total += 1
                text = row["text"]
                digest = _digest(text)
                if digest in seen:
                    continue
                words = [text[start:end].lower() for start, end, *_ in row["homographs"]]
                if per_word and all(counts[w] >= per_word for w in words):
                    continue
                seen.add(digest)
                counts.update(words)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                if kept % 100_000 == 0:
                    log(f"{kept} phrases of {total}, {len(counts)} homograph spellings")
            if limit and kept >= limit:
                break
    log(f"{kept} phrases of {total}, {len(counts)} homograph spellings")
    return kept


# --- labeling with a teacher ----------------------------------------------------------------


def readings_at(text: str, start: int, end: int, positions: Sequence[int]) -> list[str]:
    """A homograph's readings with "+" before each stressed position (lower case)."""
    word = text[start:end].lower()
    return [word[: p - start] + "+" + word[p - start :] for p in positions]


def label_rows(teacher: Any, rows: list[Row], *, relabel: bool = False) -> None:
    """Fill ``probs`` of unlabeled homographs (all with ``relabel``) with the teacher's
    probabilities: ``teacher.probabilities_many`` over all rows at once when the teacher has
    it, else ``teacher.probabilities(text, homographs)`` per row. A homograph the teacher does
    not read stays unlabeled."""
    asked: list[tuple[str, list[tuple[int, int, list[str]]]]] = []
    targets: list[Row] = []
    for row in rows:
        text = row["text"]
        homographs = [
            (start, end, readings_at(text, start, end, positions))
            for start, end, positions, probs in row["homographs"]
            if probs is None or relabel
        ]
        if homographs:
            asked.append((text, homographs))
            targets.append(row)
    if not asked:
        return
    many = getattr(teacher, "probabilities_many", None)
    answers = many(asked) if many else [teacher.probabilities(t, h) for t, h in asked]
    for row, found in zip(targets, answers, strict=True):
        for item in row["homographs"]:
            probs = found.get((item[0], item[1]))
            if probs is not None and (item[3] is None or relabel):
                item[3] = [round(float(p), 4) for p in probs]


def label(
    teacher: Any, source: str | Path, out: str | Path, *, relabel: bool = False,
    window: int = 20000, log: Callable[[str], None] = print,
) -> int:  # fmt: skip
    """Label the phrases of ``source`` into ``out``; phrases left without a labeled homograph
    are dropped. Returns the count written."""
    written = done = 0
    with Path(out).open("w", encoding="utf-8") as handle:
        for rows in _read_windows(Path(source), window):
            label_rows(teacher, rows, relabel=relabel)
            for row in rows:
                row["homographs"] = [h for h in row["homographs"] if h[3] is not None]
                if row["homographs"]:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
            done += len(rows)
            log(f"{done} phrases labeled, {written} kept")
    return written


def _read_windows(path: Path, size: int) -> Iterator[list[Row]]:
    rows: list[Row] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if len(rows) >= size:
                yield rows
                rows = []
    if rows:
        yield rows


class PhraseLines(Sequence[Row]):
    """Labeled phrases of jsonl files, parsed on access: millions of phrases take the size of
    their files, in one buffer that data loader processes share instead of copying. Phrases
    without a labeled homograph or longer than ``MAX_CHARS`` are skipped."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        buffer = bytearray()
        for path in paths:
            buffer += Path(path).read_bytes()
            if buffer and not buffer.endswith(b"\n"):
                buffer += b"\n"
        self._buffer = bytes(buffer)
        del buffer
        breaks = np.flatnonzero(np.frombuffer(self._buffer, dtype=np.uint8) == ord("\n"))
        starts = np.concatenate([[0], breaks[:-1] + 1]) if len(breaks) else breaks
        self._spans = np.stack([starts, breaks], axis=1)
        sizes = np.array([self._size(i) for i in range(len(self._spans))], dtype=np.int32)
        self._spans = self._spans[sizes > 0]
        self.lengths = sizes[sizes > 0]  # characters of every phrase

    def _line(self, index: int) -> bytes:
        start, end = self._spans[index]
        return self._buffer[start:end]

    def _size(self, index: int) -> int:
        """Characters of the phrase; 0 — not a training phrase."""
        line = self._line(index)
        if not line.strip():
            return 0
        row = json.loads(line)
        size = len(row["text"])
        return size if size <= MAX_CHARS and any(h[3] is not None for h in row["homographs"]) else 0

    def __len__(self) -> int:
        return len(self._spans)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        return json.loads(self._line(index))


# --- training groups ----------------------------------------------------------------------------

Group = tuple[list[int], list[float], float]


def groups_of(row: Row, vowels: Callable[[str], bool]) -> list[Group]:
    """Candidate groups of a phrase: ``(positions, target, kind)``; kind 1 — a labeled
    homograph (target — its probabilities), 0 — a single-reading word (candidates — the vowels
    of the word, target — the stressed one; at most ``MAX_KNOWN`` per phrase)."""
    text = row["text"]
    out: list[Group] = []
    for _start, _end, positions, probs in row["homographs"]:
        if probs is not None and len(positions) <= MAX_CANDIDATES:
            out.append((list(positions), list(probs), 1.0))
    words: list[Group] = []
    for position in row["known"]:
        left = position
        while left > 0 and text[left - 1].isalpha():
            left -= 1
        right = position
        while right < len(text) and text[right].isalpha():
            right += 1
        candidates = [p for p in range(left, right) if vowels(text[p])]
        if 1 < len(candidates) <= MAX_CANDIDATES and position in candidates:
            words.append((candidates, [float(p == position) for p in candidates], 0.0))
    random.Random(len(text)).shuffle(words)
    return out + words[:MAX_KNOWN]


def _is_vowel(letters: frozenset[str], char: str) -> bool:
    return char.lower() in letters


def vowel_test(code: str) -> Callable[[str], bool]:
    """``char → is it a vowel letter`` of the language (its phonology and the core's)."""
    phonology = importlib.import_module(f"vocula.lang.{code}.phonology").PHONOLOGY
    from ..lang.ru.phonology import PHONOLOGY as CORE

    letters = (phonology.vowel_letters or "") + CORE.vowel_letters + "aeiouyàèéìòóùáíúâêôãõ"
    return partial(_is_vowel, frozenset(letters))  # not a lambda: loader processes pickle it


def encode_group_arrays(groups: list[Group]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos = np.full((len(groups), MAX_CANDIDATES), -1, dtype=np.int64)
    target = np.zeros((len(groups), MAX_CANDIDATES), dtype=np.float32)
    kind = np.zeros(len(groups), dtype=np.float32)
    for g, (positions, probs, weight) in enumerate(groups):
        pos[g, : len(positions)] = positions
        target[g, : len(probs)] = probs
        kind[g] = weight
    return pos, target, kind
