"""User pronunciations: an exceptions dictionary and inline readings in text."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from . import phones

_WORD_BODY = r"(?:[^\W_]|\+)+(?:-(?:[^\W_]|\+)+)*"  # letters of any script
_WORD = re.compile(_WORD_BODY)
_SPACE = re.compile(r"\s+")
_NOT_WORD = re.compile(r"(?:[^\w'+-]|_)+")


class UserDict:
    """Mapping "word or phrase → reading".

    Keys are stored lowercase with single spaces.
    """

    def __init__(self, entries: Mapping[str, str] | None = None) -> None:
        self.entries: dict[str, str] = {}
        self._pattern: re.Pattern[str] | None = None
        for word, reading in (entries or {}).items():
            self.add(word, reading)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, word: object) -> bool:
        return isinstance(word, str) and _SPACE.sub(" ", word.strip().lower()) in self.entries

    def add(self, word: str, reading: str) -> None:
        word, reading = _SPACE.sub(" ", word.strip().lower()), reading.strip()
        if not word or not reading:
            raise ValueError("empty word or reading in the user dictionary")
        if reading.startswith("{") and reading.endswith("}"):
            phones.parse(reading[1:-1])  # phoneme errors surface at load time, not at synthesis
        self.entries[word] = reading
        self._pattern = None

    def update(self, other: UserDict | Mapping[str, str]) -> UserDict:
        """Add another dictionary's entries (they override matching ones) and return self."""
        for word, reading in (other.entries if isinstance(other, UserDict) else other).items():
            self.add(word, reading)
        return self

    @classmethod
    def load(cls, path: str | Path) -> UserDict:
        """Read an exceptions file: lines ``слово=чт+ение`` or ``word<TAB>reading[<TAB>…]``."""
        result = cls()
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        for number, raw in enumerate(lines, start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if "\t" in line:
                word, reading = (line.split("\t") + [""])[:2]
            else:
                word, sep, reading = line.partition("=")
                if not sep:
                    raise ValueError(f"{path}:{number}: expected 'word=reading' or TSV")
            try:
                result.add(word, reading)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from None
        return result

    def _compiled(self) -> re.Pattern[str]:
        if self._pattern is None:
            # everything that is not one plain word: phrases, "o'clock"
            special = (key for key in self.entries if not _WORD.fullmatch(key))
            phrases = sorted(special, key=len, reverse=True)
            alternatives = [
                r"\s+".join(re.escape(part) for part in key.split(" ")) for key in phrases
            ]
            phrase = rf"(?<![\w+])(?P<phrase>{'|'.join(alternatives)})(?![\w+])|" if phrases else ""
            self._pattern = re.compile(rf"{phrase}(?P<word>{_WORD_BODY})", re.IGNORECASE)
        return self._pattern

    def _reading(self, written: str, reading: str) -> str:
        # phonemes keep the word's spelling: "гиф{ɡ ˈi f}" is parsed by encode. A phrase's
        # words are joined with a hyphen ("Night-City{…}"): INLINE takes only one word before
        # the braces, otherwise the phrase's other words would be read a second time.
        if not reading.startswith("{"):
            return reading
        return _NOT_WORD.sub("-", written) + reading

    def _replace(self, match: re.Match[str]) -> str:
        if match.groupdict().get("phrase") is not None:
            written = match.group("phrase")
            return self._reading(written, self.entries[_SPACE.sub(" ", written.lower())])
        word = match.group("word")
        if "+" in word:  # stress set by the user overrides the dictionary
            return word
        whole = self.entries.get(word.lower())
        if whole is not None:
            return self._reading(word, whole)
        parts = word.split("-")
        return "-".join(
            self._reading(part, self.entries[key]) if key in self.entries else part
            for part, key in zip(parts, (part.lower() for part in parts), strict=True)
        )

    def apply(self, text: str) -> str:
        """Expand ``{reading}`` and replace dictionary words and phrases with their readings.

        Phoneme braces (``слово{f o n}``, ``{f o n}``) stay in the text as is.
        """
        out: list[str] = []
        end = 0
        for match in phones.INLINE.finditer(text):
            word, body = match.group("word"), match.group("body")
            out.append(self._plain(text[end : match.start()]))
            if phones.kind(word, body) == "phones":
                out.append(match.group())
            else:
                out.append(body.strip())
            end = match.end()
        out.append(self._plain(text[end:]))
        return "".join(out)

    def _plain(self, text: str) -> str:
        return self._compiled().sub(self._replace, text) if self.entries else text


_active = UserDict()


def active() -> UserDict:
    """The process-wide dictionary: ``encode`` uses it when no dictionary is passed."""
    return _active


def resolve(source: UserDict | Mapping[str, str] | str | Path | None) -> UserDict:
    """A dictionary from an object, a mapping or a file path; ``None`` gives an empty one."""
    if source is None:
        return UserDict()
    if isinstance(source, UserDict):
        return source
    if isinstance(source, (str, Path)):
        return UserDict.load(source)
    return UserDict(source)


def install(source: UserDict | Mapping[str, str] | str | Path | None) -> UserDict:
    """Install the process-wide dictionary: object, mapping or file path; ``None`` removes it."""
    global _active
    _active = resolve(source)
    return _active
