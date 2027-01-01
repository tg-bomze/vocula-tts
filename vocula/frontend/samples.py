"""Built-in sample sentences in the languages of a model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from . import languages as _languages


@dataclass(frozen=True)
class Samples:
    """Sample sentences (``Language.samples``) of one or several languages, never empty."""

    by_language: tuple[tuple[str, ...], ...]

    @property
    def texts(self) -> list[str]:
        """All sentences."""
        return [text for texts in self.by_language for text in texts]

    @property
    def usual(self) -> list[str]:
        """All sentences but the longest one of each language."""
        return [text for texts in self.by_language for text in texts[:-1] or texts]

    @property
    def short(self) -> str:
        """The shortest sentence: one word."""
        return self.by_language[0][0]

    @property
    def example(self) -> str:
        """An ordinary sentence without digits."""
        return self.by_language[0][-2:][0]

    @property
    def long(self) -> str:
        """A long sentence."""
        return self.by_language[0][-1]


def samples(language: str = "auto", languages: Sequence[str] | None = None) -> Samples:
    """Sample sentences for a model: ``language`` is its text language (``model.language``),
    ``languages`` are its languages (``model.languages``; ``None`` — the default set).

    With ``"auto"`` these are the languages detected in mixed text: the core one and those with a
    segmenter. A language without samples is a ``ValueError``."""
    from ..symbols import LANGUAGES, language_count

    if language != "auto":
        found = [_languages.get(language)]
    else:
        codes = LANGUAGES[: language_count(None)] if languages is None else languages
        known = [_languages.get(code) for code in codes]
        found = [spec for spec in known if spec.core or spec.segment is not None]
    texts = tuple(spec.samples for spec in found if spec.samples)
    if not texts:
        raise ValueError(
            f"no built-in sentences for language {language!r}: pass your own texts or add them to "
            f"the language (Language.samples, vocula/lang/{language}/samples.py)"
        )
    return Samples(texts)
