"""Russian homographs read from their sentence by neural models over onnxruntime."""

from __future__ import annotations

import gzip
import json
import os
import re
import warnings
from collections.abc import Sequence
from typing import Any

from ...homograph.choice import (
    HomographChooser,
    chosen,
    own_model,
    per_process,
    threads,
)
from ...homograph.runtime import Homograph, Span, sentence_of
from ..base import Asset
from ..common.assets import AssetError, locate
from .assets import (
    LARGE_HOMOGRAPH_MODEL,
    LARGE_HOMOGRAPH_TOKENIZER,
    YO_MODEL,
    YO_TOKENIZER,
    YO_WORDS,
)

MAX_TOKENS = 512
BATCH = 32
YO_LABEL = 2  # the «ё» class of YoModel (labels NO_YO, PUNCT, YO)
MARK_OPEN, MARK_CLOSE = "<w>", "</w>"

# characters the model saw in training; the rest of a sentence is dropped
_MODEL_CHAR = re.compile(r"[a-zA-Z0-9\sа-яА-ЯёЁ—.,!?:;\"'(){}\[\]«»„“”-]")
_TOKEN = re.compile(r"\w+|[^\w\s]+")
_CAPS = re.compile(r"[A-ZА-ЯЁ]{2,}")
# punctuation glued to the previous token when the sentence is joined back; a hyphen is glued
# on both sides, a free-standing dash keeps its spaces (it travels as "~")
_GLUED = "!\"#$%&'()*,./:;<=>?@[\\]^_`{|}-"
_FREE_DASH = "~"


# --- text in the model's form ------------------------------------------------------------------


def model_view(sentence: str) -> tuple[str, list[int]]:
    """``sentence`` without the characters the model did not see, and for each kept character
    its offset in ``sentence``."""
    kept = [i for i, char in enumerate(sentence) if _MODEL_CHAR.match(char)]
    return "".join(sentence[i] for i in kept), kept


def model_tokens(sentence: str) -> tuple[list[str], list[Span]]:
    """Tokens of the model's view of ``sentence`` and their spans in ``sentence``."""
    view, kept = model_view(sentence)
    tokens: list[str] = []
    spans: list[Span] = []
    for match in _TOKEN.finditer(view.replace(" - ", f" {_FREE_DASH} ")):
        tokens.append(match.group())
        spans.append((kept[match.start()], kept[match.end() - 1] + 1))
    return tokens, spans


def join_tokens(tokens: Sequence[str]) -> str:
    """Tokens → model text: spaces between tokens, none before glued punctuation."""
    text = " ".join(tokens)
    for char in _GLUED:
        if char == "-":
            text = text.replace(" -", "-").replace("- ", "-")
        text = text.replace(" " + char, char)
    return text.replace(_FREE_DASH, "-")


def model_text(sentence: str, target: Span) -> str | None:
    """``sentence`` in the model's form with the token at ``target`` wrapped in ``<w>…</w>``;
    ``None`` if no token covers ``target``."""
    tokens, spans = model_tokens(sentence)
    context = [token.lower() if _CAPS.fullmatch(token) else token for token in tokens]
    for i, (start, end) in enumerate(spans):
        if start <= target[0] and target[1] <= end:
            context[i] = f" {MARK_OPEN}{tokens[i].lower()}{MARK_CLOSE} "
            return join_tokens(context)
    return None


def _softmax(logits: Any) -> Any:
    import numpy as np

    shifted = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


class _OnnxModel:
    """An onnxruntime session (CPU by default) with its ``tokenizers`` tokenizer (truncated,
    padded)."""

    def __init__(
        self, model: str, tokenizer: str, threads: int, pad: str,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:  # fmt: skip
        import onnxruntime
        from tokenizers import Tokenizer

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads if threads > 0 else min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        if "CUDAExecutionProvider" in providers and hasattr(onnxruntime, "preload_dlls"):
            onnxruntime.preload_dlls()
        self.session = onnxruntime.InferenceSession(model, options, providers=list(providers))
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(MAX_TOKENS)
        pad_id = self.tokenizer.token_to_id(pad)
        self.tokenizer.enable_padding(pad_id=0 if pad_id is None else pad_id, pad_token=pad)

    def logits(self, encoded: Sequence[Any]) -> Any:
        import numpy as np

        feed = {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], np.int64),
        }
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        (logits,) = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})
        return logits


class HomographModel(_OnnxModel):
    """The cross-encoder: which reading of a homograph fits its sentence."""

    def __init__(
        self, model: str, tokenizer: str, threads: int = 0, *, batch: int = BATCH,
        providers: Sequence[str] = ("CPUExecutionProvider",),
    ) -> None:  # fmt: skip
        super().__init__(model, tokenizer, threads, pad="<pad>", providers=providers)
        self.batch = batch

    def scores(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Probability that the reading fits, for each (model text, reading) pair. More pairs
        than a batch are run in order of length, so the batches are dense."""
        order = list(range(len(pairs)))
        if len(pairs) > self.batch:
            order.sort(key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        out = [0.0] * len(pairs)
        for first in range(0, len(order), self.batch):
            chunk = order[first : first + self.batch]
            encoded = self.tokenizer.encode_batch([pairs[i] for i in chunk])
            for i, p in zip(chunk, _softmax(self.logits(encoded))[:, 1], strict=True):
                out[i] = float(p)
        return out

    def probabilities(self, text: str, homographs: Sequence[Homograph]) -> dict[Span, list[float]]:
        """``(start, end, readings)`` of homographs in ``text`` → the probability of each reading
        (the "fits" scores normalized over the readings). A homograph the model cannot see
        (dropped characters) gets no entry."""
        return self.probabilities_many([(text, homographs)])[0]

    def probabilities_many(
        self, items: Sequence[tuple[str, Sequence[Homograph]]]
    ) -> list[dict[Span, list[float]]]:
        """``probabilities`` of many texts in shared batches (``Language.homograph_teacher``:
        ``vocula.homograph.data.label`` labels a corpus with it)."""
        pairs: list[tuple[str, str]] = []
        groups: list[tuple[int, Span, int, int]] = []
        for row, (text, homographs) in enumerate(items):
            for start, end, readings in homographs:
                offset, sentence = sentence_of(text, (start, end))
                marked = model_text(sentence, (start - offset, end - offset))
                if marked is None or len(readings) < 2:
                    continue
                groups.append((row, (start, end), len(pairs), len(readings)))
                pairs.extend((marked, reading) for reading in readings)
        out: list[dict[Span, list[float]]] = [{} for _ in items]
        if not pairs:
            return out
        scores = self.scores(pairs)
        for row, span, first, count in groups:
            group = scores[first : first + count]
            total = sum(group)
            out[row][span] = [p / total for p in group] if total > 0 else [1.0 / count] * count
        return out

    def choose(self, text: str, homographs: Sequence[Homograph]) -> dict[Span, str]:
        """``(start, end, readings)`` of homographs in ``text`` → the chosen reading per span.
        A homograph the model cannot see (dropped characters) gets no entry."""
        readings = {(start, end): list(options) for start, end, options in homographs}
        return {
            span: readings[span][probs.index(max(probs))]
            for span, probs in self.probabilities(text, homographs).items()
        }


def _unmarked(sentence: str) -> tuple[str, dict[int, int]]:
    """``sentence`` in lower case without "+", and the offset of each kept character in it."""
    kept = [i for i, char in enumerate(sentence) if char != "+"]
    return "".join(sentence[i] for i in kept).lower(), {at: i for i, at in enumerate(kept)}


class YoModel(_OnnxModel):
    """The «е»/«ё» token classifier: the probability that a word of its list takes «ё»."""

    def __init__(self, model: str, tokenizer: str, words: Sequence[str], threads: int = 0) -> None:
        super().__init__(model, tokenizer, threads, pad="[PAD]")
        self.words = frozenset(words)

    def probabilities(self, text: str, spans: Sequence[Span]) -> dict[Span, float]:
        """Probability of «ё» for each word span of ``text``; one model run per sentence. A span
        the tokenizer cut off (past ``MAX_TOKENS``) gets no entry."""
        sentences: dict[int, tuple[str, list[Span]]] = {}
        for span in spans:
            offset, sentence = sentence_of(text, span)
            sentences.setdefault(offset, (sentence, []))[1].append(span)
        out: dict[Span, float] = {}
        items = list(sentences.items())
        for first in range(0, len(items), BATCH):
            batch = items[first : first + BATCH]
            views = [_unmarked(sentence) for _, (sentence, _) in batch]
            encoded = self.tokenizer.encode_batch([view for view, _ in views])
            scores = _softmax(self.logits(encoded))
            for (offset, (_, wanted)), (_, place), item, rows in zip(
                batch, views, encoded, scores, strict=True
            ):
                words = _word_scores(item, rows)
                for span in wanted:
                    at = place.get(span[0] - offset)
                    found = next((p for (s, e), p in words if at is not None and s <= at < e), None)
                    if found is not None:
                        out[span] = found
        return out


def _word_scores(encoding: Any, rows: Any) -> list[tuple[Span, float]]:
    """Per word of an encoded sentence: its character span and the «ё» probability averaged over
    its pieces."""
    import numpy as np

    groups: dict[int, list[int]] = {}
    for index, word in enumerate(encoding.word_ids):
        if word is not None:
            groups.setdefault(word, []).append(index)
    out: list[tuple[Span, float]] = []
    for indices in groups.values():
        span = (encoding.offsets[indices[0]][0], encoding.offsets[indices[-1]][1])
        out.append((span, float(np.mean(rows[indices], axis=0)[YO_LABEL])))
    return out


# --- loading -----------------------------------------------------------------------------------


def enabled() -> bool:
    """A homograph model is chosen for Russian (``vocula.homograph.choice``)."""
    return chosen("ru") is not None


def _files(what: str, *assets: Asset) -> list[str] | None:
    """Local paths of the files (downloaded on first use), or ``None`` with a warning."""
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError as error:
        message = f"{what}: {error.name} is not installed (pip install onnxruntime tokenizers)"
        warnings.warn(message, stacklevel=4)
        return None
    try:
        return [str(locate(asset)) for asset in assets]
    except AssetError as error:
        warnings.warn(f"{what}: {error}", stacklevel=4)
        return None


def homograph_model() -> HomographChooser | None:
    """The stress homograph model chosen for Russian (``vocula.homograph.choice``), one per
    process, or ``None``: homographs are off, or the model cannot run (a warning says why)."""
    directory = chosen("ru")
    return None if directory is None else own_model(directory)


def homograph_teacher(device: str = "cpu", batch: int = 512) -> HomographModel | None:
    """The large homograph model as a teacher of the small one (``Language.homograph_teacher``):
    on ``device="cuda"`` a separate GPU session with large batches, on the CPU one per
    process."""
    files = _files("Russian homograph teacher", LARGE_HOMOGRAPH_MODEL, LARGE_HOMOGRAPH_TOKENIZER)
    if files is None:
        return None
    if not device.startswith("cuda"):
        return per_process("ru-teacher", lambda: HomographModel(*files, threads=threads()))
    providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
    model = HomographModel(*files, batch=batch, providers=providers)
    if model.session.get_providers()[0] != providers[0]:
        raise RuntimeError(
            "CUDA is not available to onnxruntime (pip install onnxruntime-gpu); "
            f"providers: {model.session.get_providers()}"
        )
    return model


def yo_model() -> YoModel | None:
    """The «е»/«ё» model of this process, or ``None``: homographs are off, or it is unavailable (a
    warning says why)."""

    def load() -> YoModel | None:
        files = _files("Russian «ё» by word frequencies only", YO_MODEL, YO_TOKENIZER, YO_WORDS)
        if files is None:
            return None
        model, tokenizer, words = files
        with gzip.open(words, "rt", encoding="utf-8") as stream:
            listed = json.load(stream)
        return YoModel(model, tokenizer, list(listed), threads=threads())

    return per_process("ru-yo", load) if enabled() else None
