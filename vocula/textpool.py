"""Text utterances for synthesis and a frontend process pool (no torch)."""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any

from .frontend import encode
from .frontend.language import split_sentences
from .frontend.samples import samples
from .frontend.userdict import UserDict
from .homograph.choice import Choice, use
from .lang.ru import NothingToPronounce
from .lang.ru.phrase import ensure_terminal_punctuation, split_clause
from .types import Utterance

Encoder = Callable[[str, bool], Utterance]  # (text, normalize) → utterance


def split_utterances(
    piece: str, normalize: bool, encoder: Encoder, limit: int
) -> Iterator[Utterance]:
    """Sentence → utterances of at most ``limit`` tokens; nothing to pronounce → none."""
    try:
        utt = encoder(piece, normalize)
    except NothingToPronounce:
        return
    # normalization may expand an abbreviation into a sentence end: split again by the
    # normalized text (it already carries the normalizer's "+")
    parts = split_sentences(utt.text) if normalize else [piece]
    if len(parts) > 1:
        for part in parts:
            yield from split_utterances(part, False, encoder, limit)
    elif len(utt) <= limit:
        yield utt
    else:
        halves = split_clause(utt.text)
        if not halves:
            raise ValueError(f"word too long for synthesis: {piece[:40]!r}")
        for part in halves:
            yield from split_utterances(part, False, encoder, limit)


def text_sentences(text: str) -> list[str]:
    """Text → sentences (before normalization)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty text")
    return split_sentences(ensure_terminal_punctuation(text))


# --------------------------------------------------------------------------------------------
# pool process
# --------------------------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _warm(
    userdict: UserDict | None, language: str, languages: Sequence[str] | None, mode: str
) -> None:
    """Parse the built-in sentences: loads the dictionaries and models of the languages."""
    for text in samples(language, languages).texts:
        encode(text, stress_mode=mode, userdict=userdict, language=language, languages=languages)


def _init_worker(
    userdict: UserDict | None,
    homographs: Choice | None,
    language: str,
    languages: Sequence[str] | None,
) -> None:
    _WORKER["userdict"] = userdict
    _WORKER["homographs"] = homographs
    # the frontend models (a homograph model, if chosen) load here, not on the first request
    with use(homographs):
        _warm(userdict, language, languages, "lite")


_Task = tuple[Sequence[str], bool, bool, str, int, int, str, Sequence[str] | None]


def _work(task: _Task) -> list[list[Utterance]]:
    sentences, normalize, stressed, mode, max_cand, limit, language, languages = task
    words = _WORKER.get("userdict")

    def encoder(piece: str, norm: bool) -> Utterance:
        return encode(
            piece, stressed=stressed, stress_mode=mode, max_cand=max_cand, normalize=norm,
            userdict=words, language=language, languages=languages,
        )  # fmt: skip

    with use(_WORKER.get("homographs")):
        return [list(split_utterances(item, normalize, encoder, limit)) for item in sentences]


def _ready() -> int:
    return os.getpid()


def start_method() -> str:
    """``fork`` on Linux, otherwise ``spawn``."""
    return "fork" if sys.platform.startswith("linux") else "spawn"


class FrontendPool:
    """Frontend process pool (``workers`` processes, ``userdict`` — dictionary for all utterances,
    ``homographs`` — their homograph models, ``vocula.homograph.choice.parse``; ``language`` and
    ``languages`` — the model's, what the processes prepare for).

    ``start=True`` — start the processes right away (before CUDA and torch threads, see
    ``vocula/README.md``), otherwise on the first ``submit``. Processes live until ``close``.
    If one dies, the texts being parsed at that moment fail, and the next ``submit`` starts new
    processes.
    """

    def __init__(
        self,
        workers: int,
        userdict: UserDict | None = None,
        *,
        homographs: Choice | None = None,
        language: str = "auto",
        languages: Sequence[str] | None = None,
        start: bool = True,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.workers = int(workers)
        self.userdict = userdict
        self.homographs = homographs
        self.language = language
        self.languages = languages
        self._executor: ProcessPoolExecutor | None = None
        self._method = start_method()
        self._lock = threading.Lock()  # guards the executor; never held while parsing
        self._deaths = 0  # executors lost in a row, with no text parsed in between
        if start:
            if start_method() == "fork":  # frontend dictionaries before the fork, shared pages
                _warm(self.userdict, language, languages, "dict")
            pool = self._pool()
            for future in [pool.submit(_ready) for _ in range(self.workers)]:
                future.result()

    def _pool(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    self.workers,
                    mp_context=multiprocessing.get_context(self._method),
                    initializer=_init_worker,
                    initargs=(self.userdict, self.homographs, self.language, self.languages),
                )
                # a later executor starts in a process with CUDA and threads: no fork there
                self._method = "spawn"
            return self._executor

    def _drop(self, executor: ProcessPoolExecutor) -> None:
        """Forget a broken executor, unless another thread has already replaced it."""
        with self._lock:
            if self._executor is executor:
                self._executor = None
                self._deaths += 1

    def broken(self) -> bool:
        """The new processes died too, before they parsed anything. A single death does not
        count: the next ``submit`` repairs it."""
        return self._deaths > 1

    def submit(
        self,
        sentences: Sequence[str],
        *,
        normalize: bool,
        stressed: bool,
        stress_mode: str,
        max_cand: int,
        limit: int,
        chunk: int = 4,
        language: str = "auto",
        languages: Sequence[str] | None = None,
    ) -> list[Future[list[list[Utterance]]]]:
        """Hand sentences to the processes in chunks of ``chunk``; results in chunk order.
        ``language`` — the text language (``"auto"`` — detect among ``languages``)."""
        options = (normalize, stressed, stress_mode, max_cand, limit, language, languages)
        step = max(1, chunk)

        def start(executor: ProcessPoolExecutor) -> list[Future[list[list[Utterance]]]]:
            return [
                executor.submit(_work, (tuple(sentences[i : i + step]), *options))
                for i in range(0, len(sentences), step)
            ]

        executor = self._pool()
        try:
            return start(executor)
        except BrokenProcessPool:  # a process died since the last call
            self._drop(executor)
            return start(self._pool())

    def utterances(self, futures: Iterable[Future[list[list[Utterance]]]]) -> Iterator[Utterance]:
        """Utterances from ``submit`` results in order, as they become ready."""
        for future in futures:
            parsed = future.result()
            self._deaths = 0
            for parts in parsed:
                yield from parts

    def close(self) -> None:
        with self._lock:
            executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> FrontendPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
