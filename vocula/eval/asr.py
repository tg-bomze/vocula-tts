"""CER and WER: a transcription service, text normalization, edit distance."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import random
import re
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
import wave as wavefile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

ASR_RATE = 16000
FAIL_CER = 0.10  # a phrase with higher CER is a "failure"
RETRY_STATUS = frozenset((408, 409, 425, 429, 500, 502, 503, 504))
STT_PREFIX = "STT"

_TAG = re.compile(r"<[^<>\s]+>")  # fillers like «<эм>» in the reference are not spoken words
_NOT_TEXT = re.compile(r"[\W_]+")
_LATIN = re.compile(r"[A-Za-z]")


class ASR(Protocol):
    """Speech recognizer: waveforms → texts."""

    name: str

    def transcribe(self, waves: Sequence[FloatArray], sample_rate: int) -> list[str]:
        """Text for each waveform (mono float32 at ``sample_rate``)."""
        ...


def _to_asr_rate(wave: FloatArray, sample_rate: int) -> FloatArray:
    from ..data.features import resample

    mono = np.asarray(wave, dtype=np.float32).reshape(-1)
    return mono if sample_rate == ASR_RATE else resample(mono, sample_rate, ASR_RATE)


# --------------------------------------------------------------------------------------------
# transcription service
# --------------------------------------------------------------------------------------------


class ServiceError(RuntimeError):
    """Service HTTP error: status and start of the response, without URL or key."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def read_env_file(path: str | Path) -> dict[str, str]:
    """``KEY=VALUE`` lines of a ``.env`` file (``export`` and quotes are stripped); the process
    environment is not changed."""
    values: dict[str, str] = {}
    file = Path(path)
    if not file.is_file():
        return values
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.removeprefix("export ").strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def find_env_file(start: str | Path | None = None) -> Path | None:
    """Nearest ``.env`` in ``start`` (default: current directory) or above."""
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / ".env").is_file():
            return folder / ".env"
    return None


def service_settings(
    prefix: str = STT_PREFIX,
    *,
    env_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Service settings ``<prefix>_*``: the ``.env`` file (explicit or nearest), overridden by
    the environment. Keys without the prefix, lowercase: ``base_url``, ``model``, ``api_key``…"""
    path = Path(env_file) if env_file is not None else find_env_file()
    merged = dict(read_env_file(path)) if path is not None else {}
    merged.update(os.environ if environ is None else environ)
    head = prefix + "_"
    return {
        key[len(head) :].lower(): value for key, value in merged.items() if key.startswith(head)
    }


def wav_bytes(wave: FloatArray, sample_rate: int) -> bytes:
    """Waveform → mono PCM16 WAV (standard ``wave``, no dependencies)."""
    pcm = np.clip(np.asarray(wave, dtype=np.float32).reshape(-1), -1.0, 1.0)
    buffer = io.BytesIO()
    with wavefile.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes((pcm * 32767.0).round().astype("<i2").tobytes())
    return buffer.getvalue()


def multipart(
    fields: Mapping[str, str], files: Mapping[str, tuple[str, bytes, str]]
) -> tuple[bytes, str]:
    """A ``multipart/form-data`` body and its ``Content-Type``."""
    boundary = uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode()
        )
    for name, (filename, data, kind) in files.items():
        head = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: {kind}\r\n\r\n'
        )
        chunks.append(head.encode() + data + b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class ServiceASR:
    """Recognition by a ``POST {base_url}/audio/transcriptions`` service (OpenAI-compatible).

    Omitted arguments come from ``STT_BASE_URL``, ``STT_MODEL``, ``STT_API_KEY`` and the optional
    ``STT_LANGUAGE`` (``service_settings``), the hint for phrases of unknown language; without
    it the service detects the language. Audio is sent as 16 kHz PCM16 WAV, one phrase per
    request; retries on 408/409/425/429/5xx and network errors with growing backoff. ``opener``
    and ``sleep`` are replaced in tests.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        *,
        language: str | None = None,
        timeout: float = 120.0,
        retries: int = 4,
        env_file: str | Path | None = None,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = service_settings(env_file=env_file)
        base = base_url or settings.get("base_url", "")
        chosen = model or settings.get("model", "")
        if not base or not chosen:
            missing = [
                name for name, value in (("STT_BASE_URL", base), ("STT_MODEL", chosen)) if not value
            ]
            raise ValueError(f"missing {', '.join(missing)} (environment or .env)")
        self.base_url = base.rstrip("/")
        self.model = chosen
        self._api_key = api_key if api_key is not None else settings.get("api_key", "")
        # language: argument, else STT_LANGUAGE; an empty string means don't send it
        self.language = language if language is not None else settings.get("language", "")
        self.timeout = float(timeout)
        self.retries = int(retries)
        self._open = opener or urllib.request.urlopen
        self._sleep = sleep
        self.name = f"stt:{chosen}"

    def __repr__(self) -> str:  # the key is never printed
        return f"ServiceASR(model={self.model!r})"

    def _request(self, body: bytes, content_type: str) -> bytes:
        headers = {"Content-Type": content_type}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        url = f"{self.base_url}/audio/transcriptions"
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with self._open(request, timeout=self.timeout) as response:
                    return bytes(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read()[:200].decode("utf-8", "replace")
                last = ServiceError(error.code, detail)
                if error.code not in RETRY_STATUS:
                    raise last from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                last = ServiceError(0, f"{type(error).__name__}: {getattr(error, 'reason', '')}")
            if attempt < self.retries:
                self._sleep(min(30.0, 1.5 * 2**attempt) * (0.75 + 0.5 * random.random()))
        assert last is not None
        raise last

    def transcribe(self, waves: Sequence[FloatArray], sample_rate: int) -> list[str]:
        out: list[str] = []
        for wave in waves:
            fields = {"model": self.model}
            if self.language:
                fields["language"] = self.language
            audio = wav_bytes(_to_asr_rate(wave, sample_rate), ASR_RATE)
            body, kind = multipart(fields, {"file": ("audio.wav", audio, "audio/wav")})
            reply = json.loads(self._request(body, kind))
            out.append(str(reply.get("text", "")).strip())
        return out

    def for_language(self, lang: str) -> ServiceASR:
        """The same service for phrases in language ``lang``: an inventory language is sent as a
        hint, any other label (a mix of languages) goes without one; ``""`` — as configured."""
        if not lang:
            return self
        from ..frontend.languages import codes

        twin = copy.copy(self)
        twin.language = lang[:2] if lang in codes() else ""  # ISO 639-1: ptpt → pt
        return twin


def for_language(asr: ASR, lang: str) -> ASR:
    """Recognizer for phrases in language ``lang``: with the language hint if it takes one."""
    adapt = getattr(asr, "for_language", None)
    return adapt(lang) if adapt is not None else asr


# --------------------------------------------------------------------------------------------
# texts and distance
# --------------------------------------------------------------------------------------------


def _check_normalizer(normalizer: str) -> None:
    from .normalizer import check_normalizer

    check_normalizer(normalizer)


def spoken(text: str, normalizer: str = "vocula", language: str = "") -> str:
    """Written text → spoken words via ``normalizer``; ``ValueError`` if the normalizer fails.

    ``language`` — the phrase language; empty or a mix — decided per word by the frontend."""
    _check_normalizer(normalizer)
    if normalizer == "vocula" and _own_reading(language):
        from ..frontend import languages

        prepare = languages.get(language).prepare
        assert prepare is not None  # every language but the core has one
        return prepare(text, False, True)
    if _has_mixed(text):  # language per word, as in the frontend
        return _spoken_frontend(text)
    from .normalizer import normalize

    return normalize(text, normalizer)


def _own_reading(language: str) -> bool:
    """Whether ``language`` is a known language read on its own, not mixed with the core."""
    from ..frontend import languages

    if language not in languages.codes():
        return False
    spec = languages.get(language)
    return not spec.core and spec.segment is None


def _has_mixed(text: str) -> bool:
    """Whether the frontend finds words of a language that mixes with the core (Kazakh):
    «Мен 2024 жылы туылдым.» has no Kazakh-only letters, yet the text is Kazakh."""
    from ..frontend import languages
    from ..frontend.language import segment

    core = languages.core().code
    return any(span.language != core for span in segment(text))


def _spoken_frontend(text: str) -> str:
    """Text → spoken words by the Vocula frontend: numbers, abbreviations and signs are expanded
    in the language of each word."""
    from ..frontend import encode
    from ..lang.ru import NothingToPronounce

    try:
        return encode(text, stress_mode="none").text
    except (NothingToPronounce, ValueError) as err:
        raise ValueError(str(err)) from err


def _latin_script(language: str) -> bool:
    from ..frontend import languages

    return language in languages.codes() and languages.get(language).script == "Latn"


def latin_to_cyrillic(text: str, normalizer: str = "vocula") -> str:
    """Latin words and abbreviations → Cyrillic (``email`` → «имейл»)."""
    _check_normalizer(normalizer)
    from .normalizer import latin

    return latin(text, normalizer)


def _own_non_cyrillic(language: str) -> bool:
    from ..frontend import languages

    return language in languages.codes() and languages.get(language).script not in (
        "",
        "Latn",
        "Cyrl",
    )


def normalize_text(
    text: str, *, spell_numbers: bool = False, normalizer: str = "vocula", language: str = ""
) -> str:
    """Normalize text for CER: NFC, no U+0301, lowercase, "ё" → "е", no "+", tags or
    punctuation.

    ``spell_numbers`` marks an ASR hypothesis: digits are spelled out in words of ``language`` and,
    unless it is written in Latin, Latin script is read as Cyrillic (before lowercasing, since
    abbreviations differ by case). If the normalizer fails, the text is left as is and honestly
    counts as errors.
    """
    _check_normalizer(normalizer)
    text = unicodedata.normalize("NFC", text).replace("\u0301", "")
    text = _TAG.sub(" ", text)
    if spell_numbers and any(char.isdigit() for char in text):
        with contextlib.suppress(ValueError):
            text = spoken(text, normalizer, language)
    if spell_numbers and _LATIN.search(text) and not _latin_script(language):
        with contextlib.suppress(ValueError):
            if _own_non_cyrillic(language):
                text = spoken(text, normalizer, language)
            else:
                text = latin_to_cyrillic(text, normalizer)
    text = unicodedata.normalize("NFC", text.lower().replace("ё", "е").replace("+", ""))
    return " ".join(_NOT_TEXT.sub(" ", text).split())


def _codes(value: str | Sequence[int] | NDArray[Any]) -> NDArray[np.int64]:
    if isinstance(value, str):
        return np.frombuffer(value.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    return np.asarray(value, dtype=np.int64).reshape(-1)


def edit_distance(a: str | Sequence[int], b: str | Sequence[int]) -> int:
    """Levenshtein distance (insertion, deletion, substitution cost 1 each) over string
    characters or elements of integer sequences."""
    first, other = _codes(a), _codes(b)
    if not first.size or not other.size:
        return int(first.size + other.size)
    offsets = np.arange(other.size + 1, dtype=np.int64)
    row = offsets.copy()
    for index, code in enumerate(first, 1):
        current = np.empty_like(row)
        current[0] = index
        current[1:] = np.minimum(row[:-1] + (other != code), row[1:] + 1)
        # insertions: cur[j] = min_k<=j (cur[k] + j − k), a running minimum instead of a j loop
        row = np.minimum.accumulate(current - offsets) + offsets
    return int(row[-1])


def word_distance(reference: str, hypothesis: str) -> int:
    """Word-level Levenshtein distance (words are ids in a vocabulary shared by the pair)."""
    vocabulary: dict[str, int] = {}
    ref = [vocabulary.setdefault(word, len(vocabulary)) for word in reference.split()]
    hyp = [vocabulary.setdefault(word, len(vocabulary)) for word in hypothesis.split()]
    return edit_distance(ref, hyp)


def cer(reference: str, hypothesis: str) -> float:
    """CER of already normalized strings; for an empty reference, 0 if the hypothesis is empty,
    else 1."""
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


def wer(reference: str, hypothesis: str) -> float:
    """WER of already normalized strings (by words)."""
    words = len(reference.split())
    if not words:
        return 0.0 if not hypothesis.split() else 1.0
    return word_distance(reference, hypothesis) / words


def aggregate(cers: Sequence[float], threshold: float = FAIL_CER) -> dict[str, float | int]:
    """Mean CER and failure share (CER > ``threshold``)."""
    if not cers:
        return {"mean": float("nan"), "fail_share": float("nan"), "n": 0}
    values = np.asarray(cers, dtype=np.float64)
    return {
        "mean": float(values.mean()),
        "fail_share": float((values > threshold).mean()),
        "n": int(values.size),
    }


def transcribe(
    asr: ASR,
    waves: Sequence[FloatArray],
    sample_rate: int,
    batch_size: int = 16,
    *,
    errors: list[str] | None = None,
) -> list[str | None]:
    """Recognize waveforms in batches (memory is bounded by the batch).

    A failed batch is recognized phrase by phrase; a phrase that still fails gets hypothesis
    ``None``, and the reason goes to ``errors`` (if the list is given).
    """
    out: list[str | None] = []
    for start in range(0, len(waves), batch_size):
        chunk = waves[start : start + batch_size]
        try:
            out.extend(asr.transcribe(chunk, sample_rate))
            continue
        except Exception as err:  # noqa: BLE001 — a failed batch must not break evaluation
            if len(chunk) == 1:
                out.append(None)
                if errors is not None:
                    errors.append(f"{type(err).__name__}: {err}")
                continue
        for wave in chunk:
            try:
                out.extend(asr.transcribe([wave], sample_rate))
            except Exception as err:  # noqa: BLE001
                out.append(None)
                if errors is not None:
                    errors.append(f"{type(err).__name__}: {err}")
    return out


def score(
    references: Sequence[str],
    hypotheses: Sequence[str | None],
    *,
    normalizer: str = "vocula",
    languages: Sequence[str] | None = None,
) -> dict[str, Any]:
    """CER and WER over reference–hypothesis pairs (``languages`` — the language of each).

    The ``aggregate`` summary over recognized phrases plus ``failed`` (hypothesis ``None``),
    ``wer_mean``, ``corpus_cer``/``corpus_wer`` (total edits over total length),
    ``cer_nospace`` (corpus CER without spaces) and per-phrase ``cers``/``wers`` (``None`` for
    unrecognized ones).
    """
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses differ in number")
    spoken_in = [""] * len(references) if languages is None else languages
    cers: list[float | None] = []
    wers: list[float | None] = []
    chars = char_edits = words = word_edits = bare = bare_edits = 0
    for ref, hyp, lang in zip(references, hypotheses, spoken_in, strict=True):
        if hyp is None:
            cers.append(None)
            wers.append(None)
            continue
        a = normalize_text(ref, normalizer=normalizer)
        b = normalize_text(hyp, spell_numbers=True, normalizer=normalizer, language=lang)
        cers.append(cer(a, b))
        wers.append(wer(a, b))
        chars += len(a)
        char_edits += edit_distance(a, b)
        words += len(a.split())
        word_edits += word_distance(a, b)
        bare_a, bare_b = a.replace(" ", ""), b.replace(" ", "")
        bare += len(bare_a)
        bare_edits += edit_distance(bare_a, bare_b)
    done = [value for value in cers if value is not None]
    done_w = [value for value in wers if value is not None]
    nan = float("nan")
    return {
        **aggregate(done),
        "failed": len(cers) - len(done),
        "wer_mean": float(np.mean(done_w)) if done_w else nan,
        "corpus_cer": char_edits / chars if chars else nan,
        "corpus_wer": word_edits / words if words else nan,
        "cer_nospace": bare_edits / bare if bare else nan,
        "cers": cers,
        "wers": wers,
    }
