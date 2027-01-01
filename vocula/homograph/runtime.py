"""The homograph model at run time: numpy and onnxruntime only (no torch)."""

from __future__ import annotations

import json
import os
import re
import string
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = 1
CONFIG_FILE = "config.json"
GRAPH_FILE = "model.onnx"
INT8_GRAPH_FILE = "model.int8.onnx"
DIGITS = "0123456789"
PUNCT = " .,!?:;-—–\"'«»()…/"
PAD, UNK, LATIN = 0, 1, 2  # LATIN — a Latin letter outside the alphabet
SPECIALS = 3
MAX_CHARS = 400  # a longer sentence is cut to a window around the homograph
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")

Span = tuple[int, int]
Homograph = tuple[int, int, Sequence[str]]
SentenceOf = Callable[[str, Span], tuple[int, str]]


@dataclass
class ModelConfig:
    """Model description stored next to its weights."""

    alphabet: str  # lower-case letters, in id order (after SPECIALS)
    languages: tuple[str, ...] = ()
    dim: int = 256
    layers: int = 6
    heads: int = 4
    ff: int = 1024
    dropout: float = 0.1
    max_chars: int = 512  # position table size
    format: int = FORMAT
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def vocab(self) -> int:
        return SPECIALS + len(self.alphabet) + len(DIGITS) + len(PUNCT)

    def save(self, directory: str | Path) -> None:
        path = Path(directory) / CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["languages"] = list(self.languages)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> ModelConfig:
        data = json.loads((Path(directory) / CONFIG_FILE).read_text(encoding="utf-8"))
        if int(data.get("format", 0)) > FORMAT:
            raise ValueError(f"{directory}: homograph model format {data['format']} is newer")
        data["languages"] = tuple(data.get("languages", ()))
        return cls(**data)


def alphabet_for(code: str) -> str:
    """Letters of a language's model: the script's base letters (Cyrillic — the Russian ones,
    Latin — a–z) and the letters the language adds (``Phonology.letters``)."""
    import importlib

    phonology = importlib.import_module(f"vocula.lang.{code}.phonology").PHONOLOGY
    language = importlib.import_module(f"vocula.lang.{code}.language").LANGUAGE
    if language.core or language.script == "Cyrl":
        from ..lang.ru.phonology import PHONOLOGY as RUSSIAN

        base = RUSSIAN.letters
    elif language.script == "Latn":
        base = string.ascii_lowercase
    else:
        base = ""
    return "".join(dict.fromkeys(base + phonology.letters.lower()))


class Alphabet:
    """Characters → ids: letters of the alphabet, digits, punctuation; a separate upper-case
    flag. A Latin letter outside the alphabet is ``LATIN``, any other character ``UNK``, a
    whitespace character is a space."""

    def __init__(self, letters: str) -> None:
        self.table = {ch: SPECIALS + i for i, ch in enumerate(letters + DIGITS + PUNCT)}
        self.space = self.table[" "]

    def encode(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Text → (ids, upper-case flags), both as long as the text."""
        ids = np.empty(len(text), dtype=np.int64)
        upper = np.zeros(len(text), dtype=np.int64)
        for i, char in enumerate(text):
            low = char.lower()
            if low != char:
                upper[i] = 1
            found = self.table.get(low)
            if found is not None:
                ids[i] = found
            elif "a" <= low <= "z":
                ids[i] = LATIN
            elif char.isspace():
                ids[i] = self.space
            else:
                ids[i] = UNK
        return ids, upper

    def batch(self, texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Padded ``ids``, ``upper`` and ``mask`` (``True`` — a character) ``[B, L]``."""
        encoded = [self.encode(text) for text in texts]
        width = max(1, *(len(ids) for ids, _ in encoded))
        ids = np.zeros((len(texts), width), dtype=np.int64)
        upper = np.zeros_like(ids)
        mask = np.zeros((len(texts), width), dtype=bool)
        for row, (a, b) in enumerate(encoded):
            ids[row, : len(a)] = a
            upper[row, : len(b)] = b
            mask[row, : len(a)] = True
        return ids, upper, mask


def stress_index(reading: str) -> int:
    """Index of the stressed letter of a reading (in the word without "+"): the letter after
    "+", otherwise "ё" (always stressed)."""
    plus = reading.find("+")
    if plus >= 0:
        return plus
    yo = reading.lower().find("ё")
    if yo >= 0:
        return yo
    raise ValueError(f"no stress mark in {reading!r}")


def window(length: int, start: int, end: int, size: int = MAX_CHARS) -> int:
    """Start of a window of ``size`` characters around ``[start, end)`` in a text of
    ``length``."""
    if length <= size:
        return 0
    middle = (start + end) // 2
    return max(0, min(length - size, middle - size // 2))


def sentence_of(text: str, span: Span) -> tuple[int, str]:
    """The sentence of ``text`` that contains ``span``: its offset and text."""
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if match.start() >= span[1]:
            break
        start = match.end()
    following = _SENTENCE_END.search(text, span[1])
    end = following.start() if following else len(text)
    return start, text[start:end]


def _whole(text: str, span: Span) -> tuple[int, str]:
    return 0, text


class Reader(ABC):
    """Reading probabilities from per-character logits (``logits(texts)`` of a subclass)."""

    @abstractmethod
    def logits(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Per-character logits of each text."""

    def probabilities(
        self, text: str, homographs: Sequence[Homograph], sentence_of: SentenceOf | None = None
    ) -> dict[Span, list[float]]:
        """``(start, end, readings)`` → the probability of each reading. ``sentence_of(text,
        span)`` → ``(offset, sentence)`` gives the context the model reads (the model was
        trained on sentences); without it the whole text, cut to a window, is read. Readings
        with the same stressed letter share its probability."""
        split = sentence_of or _whole
        pieces: list[str] = []
        plan: list[tuple[Span, Sequence[str], int]] = []
        for start, end, readings in homographs:
            offset, sentence = split(text, (start, end))
            first = window(len(sentence), start - offset, end - offset)
            pieces.append(sentence[first : first + MAX_CHARS])
            plan.append(((start, end), readings, offset + first))
        if not pieces:
            return {}
        rows = self.logits(pieces)
        out: dict[Span, list[float]] = {}
        for row, ((start, end), readings, base) in enumerate(plan):
            positions = [start - base + stress_index(r) for r in readings]
            unique = list(dict.fromkeys(positions))
            values = np.array([rows[row][p] for p in unique], dtype=np.float64)
            values = np.exp(values - values.max())
            values /= values.sum()
            share = {p: float(v) / positions.count(p) for p, v in zip(unique, values, strict=True)}
            out[(start, end)] = [share[p] for p in positions]
        return out

    def choose(
        self, text: str, homographs: Sequence[Homograph], sentence_of: SentenceOf | None = None
    ) -> dict[Span, str]:
        """The most probable reading of each homograph."""
        readings = {(start, end): list(options) for start, end, options in homographs}
        return {
            span: readings[span][int(np.argmax(probs))]
            for span, probs in self.probabilities(text, homographs, sentence_of).items()
        }


class StressModel(Reader):
    """An exported homograph model over onnxruntime (CPU by default)."""

    def __init__(
        self,
        directory: str | Path,
        *,
        int8: bool | None = None,
        threads: int = 0,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:
        """``int8=None`` — the quantized graph when there is one."""
        import onnxruntime

        directory = Path(directory)
        self.config = ModelConfig.load(directory)
        self.alphabet = Alphabet(self.config.alphabet)
        quantized = directory / INT8_GRAPH_FILE
        use_int8 = quantized.is_file() if int8 is None else int8
        graph = quantized if use_int8 else directory / GRAPH_FILE
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads if threads > 0 else min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(graph), options, providers=list(providers))

    def logits(self, texts: Sequence[str]) -> list[np.ndarray]:
        ids, upper, mask = self.alphabet.batch(texts)
        (out,) = self.session.run(None, {"ids": ids, "upper": upper, "mask": mask})
        lengths = mask.sum(axis=1)
        return [out[i, : lengths[i]] for i in range(len(texts))]
