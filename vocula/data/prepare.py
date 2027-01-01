"""``vocula-prepare``: dataset -> alignment, features, statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import sys
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config, DataConfig, load_config
from ..frontend import encode, stressed_text
from ..frontend.fingerprint import stamp
from ..symbols import CHARS, SYMBOLS
from ..types import Stats, Utterance
from ..units import compute_stats, stats_item
from .align import (
    AlignmentSettings,
    PhoneRecognizer,
    Recognizer,
    align_utterance,
    label_table_digest,
)
from .dataset import MANIFEST, REL_CODES, REL_NONE, STATS, read_jsonl, row_language
from .features import (
    ExtractJob,
    acoustic_constants,
    continuous_pitch,
    extract_to_file,
    load_features,
    pcm_to_float,
    single_thread_worker,
    warm_up,
)
from .leakage import REPORT as LEAKAGE_REPORT
from .leakage import check_prepared, enforce, group_key, summary
from .qc import (
    LIMIT_FIELDS,
    OUTLIERS,
    check_quality,
    find_outliers,
    outlier_report,
    prepared_pitch,
    read_ids,
    reason_counts,
    write_ids,
)
from .source import Source, SplitRef, is_hub_id, local_revision, open_config, split_ref

REJECTED = "rejected.jsonl"
# default --workers: more feature processes only add start-up and memory, the aligner on the
# GPU is the bottleneck
MAX_DEFAULT_WORKERS = 32
MANIFEST_VERSION = 2
SIGNATURE_VERSION = 2
# Acoustics of datasets prepared before the fingerprint split (MANIFEST_VERSION 1): the same
# features code as FEATURE_VERSION 1. The old fingerprint reads as the new one, and an alignment
# change does not force a pyin recompute.
_LEGACY_ACOUSTIC: dict[str, Any] = {
    "feature_version": 1,
    "peak_limit": 0.99,
    "log_floor": 1e-5,
    "energy_window_hops": 4,
    "edge_pad_ms": 0.0,
    "dataset_revision": "",
}
_SHA = re.compile(r"[0-9a-f]{7,40}")
_FEATURE_NAME = re.compile(r"[0-9a-f]{16}\.npz")  # see feature_path
# "Distrust" order for several records on one phonetic word: the worst one wins.
_REL_RANK = {
    REL_NONE: 0,
    REL_CODES["confirmed"]: 1,
    REL_CODES["relabelled"]: 2,
    REL_CODES["uncertain"]: 3,
}


@dataclass
class Clip:
    """One source record in a common form."""

    id: str
    speaker: str
    split: str
    text: str  # what the frontend encodes
    stressed: bool  # text is already normalized and marked ("+", «ё»)
    text_plain: str
    audio: bytes | str  # audio bytes or a file path
    kind: str = ""
    category: str = ""
    stress_check: list[dict[str, Any]] | None = None
    group: str = ""  # one sentence across voices (group_id or its synonym text_id)
    cer: float | None = None  # recognizer-check CER, if the source provides it
    lang: str = ""  # language label from metadata (``dataset.row_language``)


# ============================================================================================
# Source: a dataset in Hugging Face format (vocula.data.source)
# ============================================================================================

DEFAULT_SPLITS: tuple[str, ...] = ("train", "validation", "test")
# columns of the text pass before acoustics: markup check and split assignment
_TEXT_COLUMNS: tuple[str, ...] = ("text", "text_stressed", "group_id")


def _stress_check(value: Any, where: str) -> list[dict[str, Any]] | None:
    """A row's ``stress_check``: a list of ``{position, outcome[, word, kind]}`` records or a
    JSON string (csv column); format in docs/training.md."""
    if value in (None, ""):
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as err:
            raise ValueError(f"{where}: stress_check is not JSON ({err})") from err
    if not isinstance(value, list) or not all(
        isinstance(entry, dict) and "position" in entry for entry in value
    ):
        raise ValueError(f"{where}: stress_check must be a list of records with position")
    return value


def _cer(value: Any, where: str) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{where}: normalized_cer is not a number") from err


def row_clip(row: dict[str, Any], split: str) -> Clip:
    """A ``Source.rows`` row (standard columns) -> ``Clip``.

    The frontend encodes ``text_stressed`` if non-empty (text already normalized and marked),
    otherwise ``text``, in which case the frontend places stress itself.
    """
    where = f"{split}, {row['id']}"
    marked = str(row.get("text_stressed") or "").strip()
    plain = str(row.get("text") or "").strip()
    text = marked or plain
    if not text:
        raise ValueError(f"{where}: empty text")
    return Clip(
        id=str(row["id"]),
        speaker=str(row["speaker"]),
        split=split,
        text=text,
        stressed=bool(marked),
        text_plain=plain,
        audio=row["audio"],
        kind=str(row.get("kind") or ""),
        category=str(row.get("category") or ""),
        stress_check=_stress_check(row.get("stress_check"), where),
        group=str(row.get("group_id") or ""),
        cer=_cer(row.get("normalized_cer"), where),
        lang=str(row.get("lang") or ""),
    )


def stress_coverage(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """How many rows (of the selected speakers) carry a non-empty ``text_stressed``."""
    marked = sum(1 for row in rows if str(row.get("text_stressed") or "").strip())
    return {
        "rows": len(rows),
        "stressed": marked,
        "stressed_share": round(marked / len(rows), 4) if rows else None,
        "column": any("text_stressed" in row for row in rows),
    }


def check_stress_input(
    coverage: dict[str, Any],
    data: DataConfig,
    *,
    allow_unstressed: bool = False,
    source: str | Path = "dataset",
    log: Callable[[str], None] | None = None,
) -> None:
    """Check the input markup before acoustics (``ValueError`` means stop).

    A ``text_stressed`` column that is empty in every row is a broken export, not an unmarked
    dataset: the audio was voiced from the markup, while the model would learn dictionary
    stress (override: ``allow_unstressed``). A marked share below ``data.min_stressed_share``
    also stops; partial markup is a warning.
    """
    rows, marked, share = coverage["rows"], coverage["stressed"], coverage["stressed_share"]
    if log is not None:
        log(f"{source}: {marked} of {rows} rows marked")
    if not rows:
        return
    if coverage["column"] and marked == 0 and not allow_unstressed:
        raise ValueError(
            f"{source}: column text_stressed exists but is empty in all {rows} rows; an export "
            "without markup? Drop the column or run with --allow-unstressed"
        )
    if share is not None and share < data.min_stressed_share:
        raise ValueError(
            f"{source}: {marked} of {rows} rows marked ({share:.1%}), "
            f"but data.min_stressed_share={data.min_stressed_share}"
        )
    if coverage["column"] and 0 < marked < rows and log is not None:
        log(
            f"WARNING, {source}: {rows - marked} rows have no text_stressed; the frontend will "
            "place their stress from the dictionary"
        )


def _row_group(row: dict[str, Any]) -> str:
    text = str(row.get("text_stressed") or "").strip() or str(row.get("text") or "")
    return group_key({"group_id": row.get("group_id") or "", "text": text})


def held_out_groups(rows: Sequence[dict[str, Any]], ratio: float) -> frozenset[str]:
    """Train groups moved to validation: share ``ratio`` by group key hash.

    The key is ``leakage.group_key``: ``group_id`` (``text_id``), otherwise the normalized text
    without "+", case and punctuation. A phrase never lands in different splits, marked or
    unmarked, and the split does not depend on row order.
    """
    groups = sorted({_row_group(row) for row in rows})
    count = max(1, round(len(groups) * ratio)) if len(groups) > 1 and ratio > 0 else 0
    ranked = sorted(groups, key=lambda k: hashlib.sha256(f"split:{k}".encode()).hexdigest())
    return frozenset(ranked[:count])


def _clips(
    source: Source,
    ref: SplitRef,
    name: str,
    voices: Sequence[str],
    held: frozenset[str] = frozenset(),
    keep_held: bool = False,
) -> Iterator[Clip]:
    """Clips of dataset split ``ref`` under the name ``name`` (streamed, audio not decoded).

    ``held`` are held-out groups: ``keep_held=False`` skips them (train), ``True`` takes only
    them (validation carved out of train).
    """
    for row in source.rows(ref, voices):
        if held and (_row_group(row) in held) != keep_held:
            continue
        yield row_clip(row, name)


def dataset_sources(
    source: Source,
    data: DataConfig,
    splits: Sequence[str] | None,
    *,
    allow_unstressed: bool = False,
    log: Callable[[str], None] | None = None,
) -> tuple[dict[str, Iterable[Clip]], dict[str, Any]]:
    """Clips of the dataset splits and an input markup summary.

    By default train, validation, test and the ``data.splits`` splits present in the dataset;
    ``splits`` is an explicit list (a missing split raises ``FileNotFoundError``). If there is
    no validation but there is train, validation is carved out of train (``held_out_groups``,
    ``data.val_ratio``). Before acoustics, all split texts go through ``check_stress_input``.
    """
    voices = tuple(data.voices)
    names = list(splits) if splits else list(dict.fromkeys([*DEFAULT_SPLITS, *data.splits]))
    refs = {name: split_ref(data, name) for name in names}
    found = {name: ref for name, ref in refs.items() if source.has(ref)}
    train_ref = split_ref(data, "train")
    derive = (
        "validation" in refs
        and "validation" not in found
        and source.has(train_ref)
        and data.val_ratio > 0
    )
    required = set(splits) if splits else {"train"}
    missing = sorted(required - set(found) - ({"validation"} if derive else set()))
    if missing:
        have = ", ".join(map(str, source.splits())) or "nothing"
        raise FileNotFoundError(
            f"{source.name}: no splits {missing} "
            f"({', '.join(str(refs[n]) for n in missing)}); has {have}"
        )
    texts = {
        name: list(source.rows(ref, voices, columns=_TEXT_COLUMNS, audio="skip"))
        for name, ref in found.items()
    }
    if found and not any(texts.values()):
        present = sorted(
            {
                str(row["speaker"])
                for ref in found.values()
                for row in source.rows(ref, None, columns=("speaker",), audio="skip")
                if row.get("speaker") is not None
            }
        )
        shown = ", ".join(present[:20]) + (
            f" … ({len(present)} in all)" if len(present) > 20 else ""
        )
        raise ValueError(
            f"{source.name}: no rows of data.voices {list(voices)}; speakers in the dataset: "
            f"{shown or 'none'} (set data.voices=[...])"
        )
    held: frozenset[str] = frozenset()
    if derive:
        train_rows = texts.get("train")
        if train_rows is None:
            train_rows = list(source.rows(train_ref, voices, columns=_TEXT_COLUMNS, audio="skip"))
        held = held_out_groups(train_rows, data.val_ratio)
        derive = bool(held)
        if derive:
            texts["validation"] = [r for r in train_rows if _row_group(r) in held]
            if "train" in texts:
                texts["train"] = [r for r in texts["train"] if _row_group(r) not in held]
        if log is not None:
            log(f"dataset has no validation: held out {len(held)} train groups (data.val_ratio)")
    coverage = stress_coverage([row for rows in texts.values() for row in rows])
    check_stress_input(
        coverage, data, allow_unstressed=allow_unstressed, source=source.name, log=log
    )
    out: dict[str, Iterable[Clip]] = {}
    for name in names:
        if name in found:
            out[name] = _clips(
                source, found[name], name, voices, held if name == "train" else frozenset()
            )
        elif name == "validation" and derive:
            out[name] = _clips(source, train_ref, name, voices, held, keep_held=True)
        elif log is not None:
            log(f"dataset has no split {refs[name]}; {name} skipped")
    return out, coverage


# ============================================================================================
# Text, mark reliability, quality control
# ============================================================================================


def feature_path(clip_id: str, split: str = "train") -> str:
    """Relative path of a features file: a hash of the id (ids may contain anything) and, for
    splits other than ``train``, of the split: ids may repeat between splits."""
    key = clip_id if split == "train" else f"{split}\0{clip_id}"
    return f"features/{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}.npz"


def _remove_features(out: Path) -> None:
    """Delete the feature files of a prepared directory (names of ``feature_path`` only)."""
    for path in list((out / "features").iterdir()):
        if _FEATURE_NAME.fullmatch(path.name):
            path.unlink()


def encode_clip(
    clip: Clip,
    max_cand: int,
    languages: Sequence[str] | None = None,
    language: str = "auto",
) -> Utterance:
    """Encode a clip's text and check the reference tokens against the core direct path.

    The direct path is ``vocula.ru.phonemize_marked``: stress-marked text -> phonemes without
    SMP hypotheses. ``ValueError`` if the text cannot be encoded or the tokens differ. Phrases
    with fillers or words of other languages are not checked: the direct path covers only the
    core inventory.
    """
    from ..lang.ru import inventory, phonemize_marked

    utt = encode(
        clip.text,
        stressed=clip.stressed,
        max_cand=max_cand,
        language=language,
        languages=languages,
    )
    if int(utt.ids.max()) < len(inventory.SYMBOLS) and not bool((utt.langs != 0).any()):
        # marked text is checked as is (strict token parity); for unmarked text "the same marks"
        # are the markup the frontend chose
        marked = clip.text if clip.stressed else stressed_text(utt)
        if tuple(utt.ids.tolist()) != tuple(phonemize_marked(marked).ids):
            raise ValueError("g2p_mismatch: frontend tokens differ from the direct G2P path")
    return utt


def _dataset_words(text: str) -> list[str]:
    """Text words numbered as in the dataset's ``stress_check``: letters only, lowercase, no
    "+", «ё» -> «е». Tokens without letters («—») are not counted; a hyphenated word is several
    words («Из-за» is two)."""
    words = []
    for token in text.split():
        for part in token.split("-"):
            letters = "".join(c for c in part.lower() if c.isalpha()).replace("ё", "е")
            if letters:
                words.append(letters)
    return words


def word_reliability(
    utt: Utterance, text: str, stress_check: Sequence[dict[str, Any]] | None
) -> str:
    """Stress mark reliability per phonetic word, one digit per word (see ``REL_CODES``).

    ``stress_check[i].position`` is the word number in dataset numbering (``_dataset_words``:
    without punctuation tokens like «—», hyphenated parts are separate words). The accentor's
    letters are the same text without "+", so the word is found in ``utt.chars`` by letter
    count, and its phonetic word in ``utt.char_word``. If the text letters and ``utt.chars``
    differ, there is nothing to match: all words get 0. A record whose ``word`` field does not
    match the word at its position is skipped.
    """
    rel = [REL_NONE] * utt.n_words
    if not stress_check:
        return "".join(map(str, rel))
    names = [CHARS[int(i)] for i in utt.chars]
    at = [i for i, name in enumerate(names) if len(name) == 1 and name.isalpha()]
    words = _dataset_words(text)
    letters = "".join(names[i] for i in at).replace("ё", "е")
    if letters != "".join(words):
        return "".join(map(str, rel))
    spans, offset = [], 0
    for word in words:
        spans.append(np.asarray(at[offset : offset + len(word)]))
        offset += len(word)
    for entry in stress_check:
        position, code = int(entry["position"]), REL_CODES.get(str(entry.get("outcome")), REL_NONE)
        if not 0 <= position < len(spans):
            continue
        if entry.get("word") is not None and _dataset_words(str(entry["word"])) != [
            words[position]
        ]:
            continue
        found = utt.char_word[spans[position]]
        found = found[found >= 0]
        if found.size:
            word = int(found[0])
            if _REL_RANK[code] >= _REL_RANK[rel[word]]:
                rel[word] = code
    return "".join(map(str, rel))


# ============================================================================================
# Files
# ============================================================================================


def _write_atomic(path: Path, text: str) -> None:
    temp = path.with_name(f"{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    _write_atomic(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_rows(path: Path) -> list[dict[str, Any]]:
    """A jsonl that may have been cut off mid-line: broken lines are skipped."""
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def _signature(
    cfg: Config,
    settings: AlignmentSettings,
    aligner: str,
    *,
    edge_pad_ms: float = 0.0,
    revision: str = "",
) -> dict[str, Any]:
    """Everything computed features (``acoustic``) and alignments (``alignment``) depend on."""
    audio = cfg.audio
    return {
        "version": SIGNATURE_VERSION,
        "acoustic": {
            "sample_rate": audio.sample_rate,
            "hop": audio.hop,
            "f0": [cfg.data.f0_method, audio.f0_min, audio.f0_max, audio.mel_fft],
            **acoustic_constants(),
            "edge_pad_ms": float(edge_pad_ms),
            "dataset_revision": revision,
        },
        "alignment": {
            "aligner": aligner,
            "settings": settings.to_dict(),
            "labels": label_table_digest(cfg.model.languages),
        },
    }


def _upgrade_signature(old: dict[str, Any] | None) -> dict[str, Any] | None:
    """Old-format fingerprint (a single dict) -> ``{acoustic, alignment}``."""
    if not old or "acoustic" in old:
        return old
    return {
        "version": 1,
        "acoustic": {
            "sample_rate": old.get("sample_rate"),
            "hop": old.get("hop"),
            "f0": old.get("f0"),
            **_LEGACY_ACOUSTIC,
        },
        "alignment": {"aligner": old.get("aligner"), "settings": old.get("alignment")},
    }


def _changes(old: dict[str, Any], new: dict[str, Any]) -> tuple[bool, bool, bool]:
    """(acoustics changed, alignment changed, revision unknown on one side).

    An empty dataset revision (not pinned and not found in download metadata) on either side
    counts as matching: otherwise pinning a revision would force a pyin recompute on the same
    files.
    """
    before, after = dict(old.get("acoustic") or {}), dict(new["acoustic"])
    unknown = before.get("dataset_revision") != after["dataset_revision"] and not (
        before.get("dataset_revision") and after["dataset_revision"]
    )
    if unknown:
        before["dataset_revision"] = after["dataset_revision"]
    return before != after, old.get("alignment") != new["alignment"], unknown


def _revision(data: DataConfig, source: Source, names: Sequence[str]) -> tuple[str, str | None]:
    """(revision for the fingerprint, revision of downloaded files). ``ValueError`` if the
    wrong one was downloaded.

    A local dataset (not from the Hub) has no revision: the fingerprint uses
    ``data.dataset_revision``.
    """
    pinned = data.dataset_revision.strip()
    files = [
        path for name in names for path in source.files(split_ref(data, name), missing_ok=True)
    ]
    on_disk = local_revision(source.root, files) if is_hub_id(data.dataset) else None
    if pinned and on_disk and _SHA.fullmatch(pinned) and not on_disk.startswith(pinned):
        raise ValueError(
            f"{source.root} holds revision {on_disk}, but data.dataset_revision={pinned}; "
            "run preparation with network access (it fetches the revision) or fix the config"
        )
    return on_disk or pinned, on_disk


def _make_pool(workers: int) -> ProcessPoolExecutor:
    """Feature worker pool: forkserver (or spawn), one thread per process.

    By now the parent already holds torch (and maybe CUDA): forking such a process triggers
    Python 3.12+ warnings, and on 3.14 fork is no longer the default anyway.
    """
    methods = multiprocessing.get_all_start_methods()
    context = multiprocessing.get_context("forkserver" if "forkserver" in methods else "spawn")
    return ProcessPoolExecutor(workers, mp_context=context, initializer=single_thread_worker)


# ============================================================================================
# Pipeline
# ============================================================================================


class _Run:
    """State of one data preparation run."""

    def __init__(
        self,
        cfg: Config,
        out: Path,
        settings: AlignmentSettings,
        recognizer: Callable[[], Recognizer],
        pool: ProcessPoolExecutor | None,
        *,
        workers: int,
        force: bool,
        align_batch: int,
        log: Callable[[str], None],
        edge_pad_ms: float = 0.0,
        excluded: frozenset[str] = frozenset(),
    ) -> None:
        self.cfg, self.out, self.settings = cfg, out, settings
        self.recognizer, self.pool = recognizer, pool
        self.force, self.align_batch, self.log = force, max(1, align_batch), log
        self.window = 4 * max(1, workers)
        self.edge_pad, self.excluded = edge_pad_ms / 1000.0, excluded
        # aligner label probabilities per phoneme for this run (manifest phone_posteriors)
        self.posteriors: dict[str, list[float]] = defaultdict(list)
        self.aligned = 0

    # --- what is already done ---
    def _prior(self, split: str) -> dict[str, dict[str, Any]]:
        if self.force:
            return {}
        rows = _read_rows(self.out / f"{split}.jsonl")
        rows += [row for row in _read_rows(self.out / REJECTED) if row.get("split") == split]
        rows += _read_rows(self.out / f"{split}.work.jsonl")
        prior: dict[str, dict[str, Any]] = {}
        for row in rows:
            if "ids" in row and "id" in row:  # error rows are not reused: recompute
                row.pop("reasons", None)
                prior[str(row["id"])] = row
        return prior

    def _text_fields(self, clip: Clip, utt: Utterance) -> dict[str, Any]:
        fields = {
            "id": clip.id,
            "speaker": clip.speaker,
            "split": clip.split,
            "text": clip.text,
            "text_plain": clip.text_plain,
            "stressed": clip.stressed,
            "kind": clip.kind,
            "category": clip.category,
            "rel": word_reliability(utt, clip.text, clip.stress_check),
        }
        if clip.group:
            fields["group_id"] = clip.group
        if clip.cer is not None:
            fields["normalized_cer"] = float(clip.cer)
        if clip.lang:
            fields["lang"] = clip.lang
        return fields

    def _error(self, clip: Clip, reason: str) -> dict[str, Any]:
        return {
            "id": clip.id,
            "speaker": clip.speaker,
            "split": clip.split,
            "text": clip.text,
            "error": reason,
        }

    # --- stages ---
    def _fresh(
        self,
        clips: Iterable[Clip],
        prior: dict[str, dict[str, Any]],
        done: dict[str, dict[str, Any]],
        order: list[str],
        emit: Callable[[dict[str, Any]], None],
    ) -> Iterator[tuple[Clip, Utterance]]:
        """Clips that need work; finished and unencodable ones are filtered out here."""
        seen: set[str] = set()
        for clip in clips:
            if clip.id in seen:
                self.log(f"  duplicate id {clip.id!r} skipped")
                continue
            seen.add(clip.id)
            order.append(clip.id)
            try:
                model = self.cfg.model
                language = row_language(model, {"lang": clip.lang})
                utt = encode_clip(clip, model.max_cand, model.languages, language)
            except ValueError as err:  # also catches NotNormalized and NothingToPronounce
                emit(self._error(clip, f"text: {err}"))
                continue
            if len(utt) > self.cfg.data.max_tokens:
                emit(self._error(clip, f"too_many_tokens: {len(utt)}"))
                continue
            old = prior.get(clip.id)
            if (
                old is not None
                and old["ids"] == utt.ids.tolist()
                and old.get("speaker") == clip.speaker
                # an older version gave equal ids of different splits one file
                and old["path"] == feature_path(clip.id, clip.split)
                and (self.out / old["path"]).exists()
            ):
                done[clip.id] = {**old, **self._text_fields(clip, utt)}
                continue
            yield clip, utt

    def _extracted(
        self, pairs: Iterable[tuple[Clip, Utterance]]
    ) -> Iterator[tuple[Clip, Utterance, dict[str, Any]]]:
        """Clip features in order; at most ``window`` jobs in the worker queue."""
        data = self.cfg.data

        def job(clip: Clip) -> ExtractJob:
            return ExtractJob(
                key=clip.id,
                source=clip.audio,
                target=str(self.out / feature_path(clip.id, clip.split)),
                audio=self.cfg.audio,
                f0_method=data.f0_method,
                min_frames=data.min_frames,
                max_frames=data.max_frames,
                overwrite=self.force,
                edge_pad=self.edge_pad,
            )

        if self.pool is None:
            for clip, utt in pairs:
                yield clip, utt, extract_to_file(job(clip))
            return
        queue: deque[tuple[Clip, Utterance, Future[dict[str, Any]]]] = deque()
        for clip, utt in pairs:
            future = self.pool.submit(extract_to_file, job(clip))
            clip.audio = ""  # the worker already has the audio bytes: do not keep a second copy
            queue.append((clip, utt, future))
            if len(queue) >= self.window:
                first, first_utt, result = queue.popleft()
                yield first, first_utt, result.result()
        while queue:
            first, first_utt, result = queue.popleft()
            yield first, first_utt, result.result()

    def _align(
        self, batch: list[tuple[Clip, Utterance, int]], emit: Callable[[dict[str, Any]], None]
    ) -> None:
        audio = self.cfg.audio
        recognizer = self.recognizer()
        stored = [
            load_features(self.out / feature_path(clip.id, clip.split)) for clip, _, _ in batch
        ]
        waves = [pcm_to_float(item["wave"]) for item in stored]
        try:
            tables: list[Any] = list(recognizer.log_probs(waves, audio.sample_rate))
        except RuntimeError as err:  # e.g., out of GPU memory: process one by one
            self.log(f"  alignment batch failed ({err}); aligning one phrase at a time")
            tables = [None] * len(batch)
        for (clip, utt, frames), item, wave, table in zip(
            batch, stored, waves, tables, strict=True
        ):
            details: dict[str, Any] = {}
            try:
                dur, qc = align_utterance(
                    recognizer,
                    utt.ids,
                    wave,
                    item["voiced"],
                    audio,
                    self.settings,
                    log_probs=table,
                    details=details,
                )
            except (ValueError, RuntimeError) as err:
                emit(self._error(clip, f"align: {err}"))
                continue
            self.aligned += 1
            for index, value in zip(details["speech"], details["token_probability"], strict=True):
                self.posteriors[SYMBOLS[int(utt.ids[index])]].append(float(value))
            qc["unknown"] = len(utt.unknown)
            emit(
                {
                    **self._text_fields(clip, utt),
                    "frames": frames,
                    "ids": utt.ids.tolist(),
                    "dur": dur.tolist(),
                    "path": feature_path(clip.id, clip.split),
                    "qc": qc,
                }
            )

    # --- whole split ---
    def split(
        self, name: str, clips: Iterable[Clip], limit: int | None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Process a split; return (accepted, rejected) and write both files."""
        prior = self._prior(name)
        work_path = self.out / f"{name}.work.jsonl"
        done: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        started, fresh = time.monotonic(), 0
        with work_path.open("a", encoding="utf-8") as work:

            def emit(row: dict[str, Any]) -> None:
                done[row["id"]] = row
                work.write(json.dumps(row, ensure_ascii=False) + "\n")
                work.flush()

            batch: list[tuple[Clip, Utterance, int]] = []
            pairs = self._fresh(islice(clips, limit), prior, done, order, emit)
            for clip, utt, result in self._extracted(pairs):
                fresh += 1
                if fresh % 200 == 0:
                    rate = fresh / max(time.monotonic() - started, 1e-6)
                    self.log(f"  {name}: {len(order)} clips, {fresh} new ({rate:.1f}/s)")
                if result["error"]:
                    emit(self._error(clip, str(result["error"])))
                    continue
                batch.append((clip, utt, int(result["frames"])))
                if len(batch) >= self.align_batch:
                    self._align(batch, emit)
                    batch = []
            if batch:
                self._align(batch, emit)

        rows = [done[key] for key in order]
        if limit is not None:  # a trial run must not erase what is ready beyond its limit
            rows += [row for key, row in prior.items() if key not in done]
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        for row in rows:
            if "error" in row:
                reasons = [row["error"]]
            else:
                reasons = check_quality(row, self.cfg.data, self.cfg.audio.frame_rate)
                if not reasons and row["id"] in self.excluded:
                    reasons = ["excluded"]
            if reasons:
                rejected.append({**row, "reasons": reasons})
            else:
                accepted.append(row)
        _write_jsonl(self.out / f"{name}.jsonl", accepted)
        others = [row for row in _read_rows(self.out / REJECTED) if row.get("split") != name]
        _write_jsonl(self.out / REJECTED, others + rejected)
        work_path.unlink(missing_ok=True)
        self.log(f"{name}: accepted {len(accepted)}, rejected {len(rejected)}, new {fresh}")
        return accepted, rejected


def build_stats(cfg: Config, out: Path, rows: Sequence[dict[str, Any]]) -> Stats:
    """``Stats`` from accepted phrases: speaker median F0, then unit and control statistics."""
    speakers = tuple(cfg.data.voices)
    loaded: list[tuple[dict[str, Any], dict[str, np.ndarray]]] = []
    pitches: dict[str, list[np.ndarray]] = {name: [] for name in speakers}
    for row in rows:
        feats = load_features(out / row["path"], wave=False)
        loaded.append((row, feats))
        # 1 Hz reference: the octave-jump filter only cares about semitone differences
        _, trust = continuous_pitch(feats["f0_hz"], feats["voiced"], 1.0)
        pitches[row["speaker"]].append(feats["f0_hz"][trust > 0.5])
    default = Stats().f0_ref_hz[0]
    f0_ref = [
        float(np.median(np.concatenate(chunks))) if chunks and sum(map(len, chunks)) else default
        for chunks in pitches.values()
    ]

    def items() -> Iterator[Any]:
        for row, feats in loaded:
            utt = encode(
                row["text"],
                stressed=row.get("stressed", True),
                max_cand=cfg.model.max_cand,
                language=row_language(cfg.model, row),
                languages=cfg.model.languages,
            )
            ref = f0_ref[speakers.index(row["speaker"])]
            f0, trust = continuous_pitch(feats["f0_hz"], feats["voiced"], ref)
            dur = np.asarray(row["dur"], dtype=np.int64)
            yield stats_item(
                utt, dur, f0, trust, feats["energy"], row["speaker"], cfg.audio.frame_rate
            )

    return compute_stats(items(), speakers, f0_ref)


def _summary(
    rows: Sequence[dict[str, Any]], rejected: Sequence[dict[str, Any]], cfg: Config
) -> dict[str, Any]:
    frames = sum(int(row["frames"]) for row in rows)
    share = [row["qc"]["one_frame_phone_fraction"] for row in rows]
    return {
        "accepted": len(rows),
        "rejected": len(rejected),
        "hours": round(frames / cfg.audio.frame_rate / 3600.0, 4),
        "one_frame_phone_fraction": round(float(np.mean(share)), 4) if share else None,
        "reasons": reason_counts(rejected),
    }


def phone_posteriors(values: dict[str, list[float]], clips: int) -> dict[str, Any]:
    """Summary of aligner label probabilities per phoneme: ``{mean, p10, count}``.

    Shows at once which phonemes the aligner does not hear (and where ``weak_alignment`` comes
    from), especially for Vocula-only substitutions: palatalized phonemes without their own
    label, fillers. Computed over phrases aligned in this run (``clips``).
    """
    phones = {
        symbol: {
            "mean": round(float(np.mean(found)), 4),
            "p10": round(float(np.percentile(found, 10)), 4),
            "count": len(found),
        }
        for symbol, found in sorted(values.items())
        if found
    }
    return {"clips": clips, "phones": phones}


def prepare(
    cfg: Config,
    *,
    splits: Sequence[str] | None = None,
    limit: int | None = None,
    device: str = "cpu",
    workers: int = 0,
    recognizer: Recognizer | None = None,
    download: bool = False,
    force: bool = False,
    align_batch: int | None = None,
    against: Sequence[str | Path] = (),
    testsets: str | Path | None = None,
    allow_unstressed: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Prepare a dataset in ``cfg.data.prepared_dir``; return the manifest.

    The source is dataset ``cfg.data.dataset`` in Hugging Face format (``vocula.data.source``);
    ``download`` fetches the needed splits' files from the Hub into ``cfg.data.raw_dir``.
    ``recognizer`` is a ready recognizer (a stub in tests); without it,
    ``PhoneRecognizer(cfg.data.aligner, device)`` is created on first need.
    ``force`` forgets previous rows and recomputes features; if the audio settings changed, the
    old feature files are deleted first. ``against`` are prepared directories whose held-out
    splits this one's ``train`` is checked against (leaks of an additional dataset);
    ``testsets`` is a directory of your own evaluation texts that must not occur in ``train``
    either (default: ``cfg.data.testsets``). ``allow_unstressed`` accepts a
    dataset with an empty ``text_stressed`` column.
    """
    say = log or (lambda message: None)
    testsets = testsets or cfg.data.testsets or None
    if testsets is not None and not Path(testsets).is_dir():
        raise FileNotFoundError(f"data.testsets: no directory {testsets}")
    data = cfg.data
    data.validate()
    out = Path(data.prepared_dir)
    (out / "features").mkdir(parents=True, exist_ok=True)
    voices = tuple(data.voices)
    settings = AlignmentSettings.from_config(data, cfg.audio)
    aligner = recognizer.name if recognizer is not None else data.aligner

    edge_pad_ms = data.edge_pad_ms
    wanted = list(splits) if splits else list(dict.fromkeys([*DEFAULT_SPLITS, *data.splits]))
    source = open_config(data, download=download, splits=wanted)
    sources, stress_input = dataset_sources(
        source, data, splits, allow_unstressed=allow_unstressed, log=say
    )
    revision, downloaded = _revision(data, source, list(sources))
    signature = _signature(cfg, settings, aligner, edge_pad_ms=edge_pad_ms, revision=revision)

    previous = _read_json(out / MANIFEST)
    old = _upgrade_signature(previous.get("signature")) if previous else None
    acoustic, alignment, unknown = _changes(old, signature) if old else (False, False, False)
    if acoustic and not force:
        raise ValueError(
            f"{out}: the dataset was prepared with other audio or feature settings; "
            "set another data.prepared_dir or pass --force"
        )
    if acoustic and (out / "features").is_symlink():  # its files are not ours to delete
        raise ValueError(
            f"{out / 'features'} is a link and holds features of other settings: delete it or "
            "set another data.prepared_dir"
        )
    if unknown and old:
        say("dataset revision of the previous or this preparation is unknown: assuming the same")
    if acoustic or alignment:
        if not acoustic:
            say("alignment settings changed: features come from the cache, aligning again")
        # rows from past runs were aligned the old way: they do not belong under the new signature
        for path in sorted(out.glob("*.jsonl")):
            say(f"removing stale {path.name}")
            path.unlink()
        if acoustic:  # reached only with force: files of the old settings must not look cached
            say("audio or feature settings changed: removing old features")
            _remove_features(out)
    if not (previous and previous.get("complete")) or force or acoustic or alignment:
        # an unfinished manifest: the next run checks settings against it
        _write_atomic(out / MANIFEST, json.dumps({"complete": False, "signature": signature}))

    excluded = frozenset(read_ids(data.exclude_ids)) if data.exclude_ids else frozenset()
    holder: list[Recognizer] = [] if recognizer is None else [recognizer]

    def get_recognizer() -> Recognizer:
        if not holder:
            say(f"loading recognizer {data.aligner} on {device}")
            holder.append(PhoneRecognizer(data.aligner, device))
        return holder[0]

    if workers > 0:
        warm_up(cfg.audio, data.f0_method)
    pool = _make_pool(workers) if workers > 0 else None
    batch_size = align_batch or (8 if device != "cpu" else 1)
    try:
        run = _Run(
            cfg,
            out,
            settings,
            get_recognizer,
            pool,
            workers=workers,
            force=force,
            align_batch=batch_size,
            log=say,
            edge_pad_ms=edge_pad_ms,
            excluded=excluded,
        )
        for name, clips in sources.items():
            run.split(name, clips, limit)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    # Manifest and statistics reflect what is on disk (including splits from past runs).
    on_disk = {
        path.stem: read_jsonl(path)
        for path in sorted(out.glob("*.jsonl"))
        if path.name != REJECTED and not path.name.endswith(".work.jsonl")
    }
    rejected_rows = _read_rows(out / REJECTED)
    stats_split = "train" if on_disk.get("train") else "all"
    stats_rows = on_disk.get("train") or [row for rows in on_disk.values() for row in rows]
    if not stats_rows:
        raise ValueError(f"{out}: no phrase passed preparation, see {REJECTED}")
    stats = build_stats(cfg, out, stats_rows)
    _write_atomic(out / STATS, json.dumps(stats.to_dict(), ensure_ascii=False, indent=2) + "\n")

    # Outliers within a voice: over phrases that passed QC (and excluded ones: otherwise the
    # exclusion file, recomputed without them, would put them back on the next run).
    kept = [row for row in rejected_rows if row.get("reasons") == ["excluded"]]
    checked = [
        *stats_rows,
        *(row for row in kept if row.get("split") == "train" or not on_disk.get("train")),
    ]
    flags = find_outliers(checked, prepared_pitch(out))
    write_ids(out / OUTLIERS, flags)
    if flags:
        say(f"outliers within a voice: {len(flags)}, see {OUTLIERS} (to exclude: data.exclude_ids)")

    leaks = check_prepared(out, against=against, testsets=testsets)
    _write_atomic(out / LEAKAGE_REPORT, json.dumps(leaks, ensure_ascii=False, indent=2) + "\n")
    try:
        enforce(leaks, data.leakage, str(out), say)
    except ValueError:  # a leaking dataset must not look finished
        _write_atomic(out / MANIFEST, json.dumps({"complete": False, "signature": signature}))
        raise

    replaced = getattr(holder[0], "replaced", None) if holder else None
    if replaced is None and previous:
        replaced = previous.get("aligner", {}).get("replaced_labels")
    posteriors = (
        phone_posteriors(run.posteriors, run.aligned)
        if run.aligned or not previous
        else previous.get("phone_posteriors")
    )
    manifest: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        "complete": True,
        "signature": signature,
        "source": data.dataset,
        "dataset": {
            "revision": data.dataset_revision,
            "downloaded_revision": downloaded,
            "columns": dict(data.columns),
            "splits": {name: str(split_ref(data, name)) for name in sources},
        },
        "input": stress_input,
        "audio": asdict(cfg.audio),
        "speakers": list(voices),
        # token contract and full code hash (rows without "+" depend on normalizer, dictionaries)
        **stamp(cfg.model.languages),
        "aligner": {
            "name": aligner,
            "settings": settings.to_dict(),
            "replaced_labels": replaced or {},
        },
        "f0_method": data.f0_method,
        "limits": {key: getattr(data, key) for key in LIMIT_FIELDS},
        "stats_split": stats_split,
        "splits": {
            name: _summary(rows, [row for row in rejected_rows if row.get("split") == name], cfg)
            for name, rows in on_disk.items()
        },
        "phone_posteriors": posteriors,
        "outliers": outlier_report(flags, len(checked), excluded=len(kept)),
        "exclude_ids": data.exclude_ids or None,
        "leakage": {
            "mode": data.leakage,
            "leaks": leaks["leaks"],
            "pairs": leaks["pairs"],
            "file": LEAKAGE_REPORT,
        },
    }
    say(f"leakage: {summary(leaks)}")
    _write_atomic(out / MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vocula-prepare", description="Vocula data preparation: alignment, F0, statistics"
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    parser.add_argument("--splits", nargs="+", default=None, help="all by default")
    parser.add_argument("--limit", type=int, default=None, help="first N clips of a split (trial)")
    parser.add_argument("--device", default=None, help="recognizer device: cuda, cpu")
    parser.add_argument(
        "--workers", type=int, default=min(MAX_DEFAULT_WORKERS, max(1, (os.cpu_count() or 2) - 1))
    )
    parser.add_argument("--align-batch", type=int, default=None, help="phrases per alignment batch")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="do not contact the Hub: read what is already downloaded",
    )
    parser.add_argument("--force", action="store_true", help="recompute everything")
    parser.add_argument(
        "--against",
        type=Path,
        nargs="+",
        default=[],
        help="prepared directories: their validation/test/homographs must not occur in train",
    )
    parser.add_argument(
        "--testsets",
        type=Path,
        default=None,
        help="directory of evaluation texts (.txt, .tsv) that must not occur in train "
        "(default: data.testsets)",
    )
    parser.add_argument(
        "--allow-unstressed",
        action="store_true",
        help="accept a dataset with an empty text_stressed column",
    )
    parser.add_argument("overrides", nargs="*", help="config overrides: data.prepared_dir=...")
    args = parser.parse_intermixed_args(argv)
    # "--splits train data.x=1": the split list also swallows config overrides; give them back
    taken = [item for item in [*(args.splits or []), *map(str, args.against)] if "=" in item]
    overrides = [*taken, *args.overrides]
    splits = [item for item in args.splits or [] if "=" not in item] or None
    against = [path for path in args.against if "=" not in str(path)]

    cfg = load_config(args.config, overrides)
    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    def log(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    manifest = prepare(
        cfg,
        splits=splits,
        limit=args.limit,
        device=device,
        workers=args.workers,
        download=not args.offline,
        force=args.force,
        align_batch=args.align_batch,
        against=against,
        testsets=args.testsets,
        allow_unstressed=args.allow_unstressed,
        log=log,
    )
    print(json.dumps(manifest["splits"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
