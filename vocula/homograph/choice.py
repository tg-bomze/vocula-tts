"""Which model reads homographs, words whose stress depends on the sentence."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol, TypeVar

from ..lang.base import Asset
from ..lang.common.assets import DATA_REPO
from .runtime import (
    CONFIG_FILE,
    GRAPH_FILE,
    INT8_GRAPH_FILE,
    Homograph,
    ModelConfig,
    Span,
    StressModel,
    sentence_of,
)

MODE_ENV = "VOCULA_HOMOGRAPHS"
THREADS_ENV = "VOCULA_HOMOGRAPH_THREADS"
TOKENIZER_FILE = "tokenizer.json"

HOMOGRAPHS_HELP = (
    "read homographs with a model (off by default): a language with a published one (ru), a "
    "published model by name (ru=large), a directory or a Hugging Face repository (uk=DIR); "
    f"several separated by commas (default: {MODE_ENV})"
)

_OFF = frozenset(("", "off", "rules", "no", "none", "0"))
_PAIR = re.compile(r"([a-z]{2,4})=(.*)", re.DOTALL)

Choice = tuple[tuple[str, str], ...]  # (language, model directory), sorted; empty — no models
Setting = str | Path | Mapping[str, str | Path]


class HomographChooser(Protocol):
    """A model that picks the reading of every homograph of a text."""

    def choose(self, text: str, homographs: Sequence[Homograph]) -> dict[Span, str]: ...


class SentenceModel:
    """``StressModel`` reading the sentence of each homograph, as in training."""

    def __init__(self, directory: str | Path, threads: int = 0) -> None:
        self.model = StressModel(directory, threads=threads)

    def probabilities(self, text: str, homographs: Sequence[Homograph]) -> dict[Span, list[float]]:
        """``(start, end, readings)`` of homographs in ``text`` → the probability of each
        reading."""
        return self.model.probabilities(text, homographs, sentence_of)

    def choose(self, text: str, homographs: Sequence[Homograph]) -> dict[Span, str]:
        """``(start, end, readings)`` of homographs in ``text`` → the chosen reading per span."""
        return self.model.choose(text, homographs, sentence_of)


# --- the setting ---------------------------------------------------------------------------------


def _directory(source: str) -> tuple[str, tuple[str, ...]]:
    """A model of one's own: its directory and the languages it reads."""
    from ..hub import resolve_source

    path = resolve_source(source).resolve()
    has_config = (path / CONFIG_FILE).is_file()
    if not any((path / name).is_file() for name in (GRAPH_FILE, INT8_GRAPH_FILE)):
        hint = f" (run vocula-homograph export {source})" if has_config else ""
        raise FileNotFoundError(f"{source}: no {GRAPH_FILE} or {INT8_GRAPH_FILE}{hint}")
    if (path / TOKENIZER_FILE).is_file():  # a cross-encoder like the published large model
        return str(path), ("ru",)
    if not has_config:
        raise FileNotFoundError(f"{source}: no {CONFIG_FILE}, not a homograph model")
    return str(path), ModelConfig.load(path).languages


def _published() -> dict[str, dict[str, tuple[Asset, ...]]]:
    """Language → its published models by name, the default first."""
    from ..frontend import languages

    models = {code: languages.get(code).homograph_models for code in languages.codes()}
    return {code: dict(found) for code, found in models.items() if found}


def _place(files: Sequence[Asset]) -> str:
    """Directory of a published model in the data repository."""
    return files[0].name.rsplit("/", 1)[0]


def _download(files: Sequence[Asset]) -> str:
    from ..lang.common.assets import locate

    return str([locate(asset) for asset in files][0].parent.resolve())


def _listed(published: Mapping[str, Mapping[str, object]]) -> str:
    return "; ".join(f"{code}: {', '.join(models)}" for code, models in published.items())


def _model(code: str, value: str) -> str:
    """Directory of the model ``value`` (a published name or a place) of language ``code``."""
    published = _published()
    models = published.get(code, {})
    for name, files in models.items():
        # the published place is the same files, at the checked revision
        if value.lower() == name or value == f"{DATA_REPO}/{_place(files)}":
            return _download(files)
    if value.lower() in {name for found in published.values() for name in found}:
        raise ValueError(
            f"homographs: language {code!r} has no published model {value!r} "
            f"(published — {_listed(published)}); give a directory or a repository of your own"
        )
    path, languages = _directory(value)
    if code not in languages:
        raise ValueError(f"homographs: {value} was trained on {list(languages)}, not {code!r}")
    return path


def _item(value: str) -> dict[str, str]:
    """One part of the setting without ``code=``: a language, or a place of a model."""
    from ..frontend import languages

    published, code = _published(), value.lower()
    if code in published:
        return {code: _download(next(iter(published[code].values())))}
    if code in languages.codes():
        raise ValueError(
            f"homographs: language {code!r} has no published model (published — "
            f"{_listed(published)}); a model of your own: {{{code!r}: directory or repository}}"
        )
    if owners := [code for code, models in published.items() if value.lower() in models]:
        raise ValueError(
            f"homographs: {value!r} of which language? For example {{{owners[0]!r}: {value!r}}}, "
            f"on the command line {owners[0]}={value}"
        )
    for code, models in published.items():
        for files in models.values():
            if value == f"{DATA_REPO}/{_place(files)}":
                return {code: _download(files)}
    path, codes = _directory(value)
    return dict.fromkeys(codes, path)


@lru_cache(maxsize=64)
def _parse(setting: str) -> Choice:
    out: dict[str, str] = {}
    for item in map(str.strip, setting.split(",")):
        pair = _PAIR.fullmatch(item)
        if pair is None:
            out.update({} if item.lower() in _OFF else _item(item))
        elif pair[2].strip().lower() in _OFF:
            out.pop(pair[1], None)
        else:
            out[pair[1]] = _model(pair[1], pair[2].strip())
    return tuple(sorted(out.items()))


def parse(setting: Setting) -> Choice:
    """A setting → the model directory of every language it switches on (see README.md);
    the files are downloaded here."""
    if isinstance(setting, Mapping):
        setting = ",".join(f"{code}={value}" for code, value in setting.items())
    return _parse(str(setting))


_ACTIVE: ContextVar[Choice | None] = ContextVar("vocula_homographs", default=None)


@contextmanager
def use(choice: Choice | None) -> Iterator[None]:
    """Encode text with this choice of models; ``None`` — the one already in force."""
    if choice is None:
        yield
        return
    token = _ACTIVE.set(choice)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active() -> Choice:
    """The choice in force: of the running ``use``, otherwise of ``VOCULA_HOMOGRAPHS``."""
    choice = _ACTIVE.get()
    return _parse(os.environ.get(MODE_ENV, "")) if choice is None else choice


def chosen(code: str) -> str | None:
    """Directory of the model that reads homographs of language ``code``; ``None`` — off."""
    return dict(active()).get(code)


# --- loading -------------------------------------------------------------------------------------

Model = TypeVar("Model")
_LOADED: dict[tuple[int, str], Any] = {}


def per_process(name: str, load: Callable[[], Model]) -> Model:
    """One model per process: an onnxruntime session inherited through ``fork`` has lost its
    thread pool, so a forked child loads its own."""
    key = (os.getpid(), name)
    if key not in _LOADED:
        for stale in [k for k in _LOADED if k[0] != key[0]]:
            del _LOADED[stale]
        _LOADED[key] = load()
    return _LOADED[key]


def threads() -> int:
    """onnxruntime threads of the models (``VOCULA_HOMOGRAPH_THREADS``; 0 — up to 4)."""
    return int(os.environ.get(THREADS_ENV, "0") or 0)


def own_model(directory: str) -> HomographChooser | None:
    """The model of a directory, or ``None`` with a warning when its runtime is missing."""

    def load() -> HomographChooser | None:
        try:
            if (Path(directory) / TOKENIZER_FILE).is_file():
                from ..lang.ru.homograph_model import HomographModel

                files = (Path(directory) / GRAPH_FILE, Path(directory) / TOKENIZER_FILE)
                return HomographModel(*map(str, files), threads=threads())
            return SentenceModel(directory, threads=threads())
        except ImportError as error:
            warnings.warn(
                f"homograph model {directory}: {error.name} is not installed "
                "(pip install onnxruntime tokenizers)",
                stacklevel=3,
            )
            return None

    return per_process(directory, load)


def mark_homographs(
    code: str, text: str, readings: Callable[[str], list[tuple[int, int, tuple[str, ...]]]]
) -> str:
    """``text`` of a rule-based language with "+" in the homographs its model has read; without
    a model the text is unchanged and the language's rules decide."""
    choice = chosen(code)
    if choice is None:
        return text
    homographs = [item for item in readings(text) if len(item[2]) > 1]
    model = own_model(choice) if homographs else None
    if model is None:
        return text
    for (start, _end), reading in sorted(model.choose(text, homographs).items(), reverse=True):
        at = reading.find("+")
        if at >= 0:
            text = text[: start + at] + "+" + text[start + at :]
    return text
