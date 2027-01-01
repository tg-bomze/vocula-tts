"""Leakage check: shared phrases between splits, datasets and your own evaluation texts."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

MODES: tuple[str, ...] = ("warn", "error", "ignore")
REPORT = "leakage.json"
TRAIN = "train"
TESTSETS = "testsets"
TESTSET_FILES: tuple[str, ...] = (".txt", ".tsv")
_NOT_WORD = re.compile(r"[^\w]+")
_EMPTY = hashlib.sha256(b"").hexdigest()


def normalized_text(text: str) -> str:
    """Text for comparison: no "+" or U+0301, lowercase, «ё» -> «е», no punctuation.

    Stress-marked and unmarked forms of the same phrase get the same key.
    """
    value = unicodedata.normalize("NFC", text).replace("́", "").replace("+", "")
    value = value.lower().replace("ё", "е")
    return " ".join(_NOT_WORD.sub(" ", value).replace("_", " ").split())


def text_key(text: str) -> str:
    """Stable hash of ``normalized_text(text)``."""
    return hashlib.sha256(normalized_text(text).encode("utf-8")).hexdigest()


def _group(row: Mapping[str, Any]) -> str:
    return str(row.get("group_id") or row.get("text_id") or "")


def group_key(row: Mapping[str, Any]) -> str:
    """Split key: an explicit group (``group_id`` / ``text_id``: one sentence across voices),
    otherwise the normalized text."""
    group = _group(row)
    if group:
        return "group:" + group
    return "text:" + text_key(str(row.get("text", "")))


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _keys(rows: Iterable[Mapping[str, Any]], audio: bool, groups: bool) -> dict[str, set[str]]:
    keys: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        row_id = str(row.get("id", ""))
        if row_id:
            keys["id:" + row_id].add(row_id)
        text = text_key(str(row.get("text", "")))
        if text != _EMPTY:  # empty text means "no text", not "the same text"
            keys["text:" + text].add(row_id)
        if groups and _group(row):
            keys["group:" + _group(row)].add(row_id)
        if audio and row.get("audio_sha256"):
            keys["audio:" + str(row["audio_sha256"])].add(row_id)
    return keys


def check_leakage(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    pairs: Sequence[tuple[str, str]] | None = None,
    audio: bool = True,
    groups: bool = True,
    limit: int = 20,
) -> dict[str, Any]:
    """Find rows shared by pairs of splits.

    ``splits`` maps a name to rows with ``id`` and ``text`` (and, if present, ``group_id`` /
    ``text_id`` and ``audio_sha256``). ``pairs`` selects which pairs to check (all by default).
    Returns ``{"leaks": number of shared keys, "pairs": {"a/b": count}, "examples": [...]}``;
    ``leaks == 0`` means no leaks.
    """
    index = {name: _keys(rows, audio, groups) for name, rows in splits.items()}
    names = list(index)
    wanted = (
        [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
        if pairs is None
        else [(a, b) for a, b in pairs if a in index and b in index and a != b]
    )
    found: dict[str, int] = {}
    examples: list[dict[str, Any]] = []
    total = 0
    for first, second in wanted:
        shared = sorted(set(index[first]) & set(index[second]))
        if not shared:
            continue
        found[f"{first}/{second}"] = len(shared)
        total += len(shared)
        for key in shared[: max(0, limit - len(examples))]:
            examples.append(
                {
                    "key": key.split(":", 1)[0],
                    first: sorted(index[first][key])[:3],
                    second: sorted(index[second][key])[:3],
                }
            )
    return {"leaks": total, "pairs": found, "examples": examples}


# ============================================================================================
# Directories and evaluation texts
# ============================================================================================


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def read_splits(
    root: str | Path, names: Sequence[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Accepted rows of a prepared directory's splits (without ``rejected`` and logs)."""
    base = Path(root)
    if names is None:
        names = [
            path.stem
            for path in sorted(base.glob("*.jsonl"))
            if path.name != "rejected.jsonl" and not path.name.endswith(".work.jsonl")
        ]
    paths = {name: base / f"{name}.jsonl" for name in names}
    return {name: _read_jsonl(path) for name, path in paths.items() if path.is_file()}


def testset_rows(root: str | Path) -> list[dict[str, Any]]:
    """Phrases of the ``.txt`` and ``.tsv`` files of a directory as rows ``{"id": "file:line",
    "text": ...}``. A line is one phrase; in a tab-separated line the first cell is a phrase, and
    so is any other cell of several words (the spoken form), while a single word is a label."""
    rows: list[dict[str, Any]] = []
    folder = Path(root)
    files = sorted(p for p in folder.glob("*") if p.suffix in TESTSET_FILES and p.is_file())
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for column, cell in enumerate(line.split("\t")):
                if cell.strip() and (column == 0 or len(cell.split()) > 1):
                    suffix = f":{column}" if column else ""
                    rows.append({"id": f"{path.name}:{number}{suffix}", "text": cell})
    return rows


def _held_out(splits: Mapping[str, Any]) -> list[str]:
    return [name for name in splits if name != TRAIN]


def check_prepared(
    root: str | Path,
    *,
    against: Sequence[str | Path] = (),
    testsets: str | Path | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Leaks of a prepared directory.

    Checked: all pairs of its splits; its ``train`` against the held-out splits of the
    ``against`` directories (e.g., an additional dataset against the main one's
    test/homographs) and against the phrases of ``testsets`` (a directory of text files,
    ``testset_rows``; ``None`` skips it). Foreign splits are named ``<directory>:<split>`` in
    the report, the text files ``testsets``.
    """
    own = read_splits(root)
    splits: dict[str, Sequence[Mapping[str, Any]]] = dict(own)
    pairs = [(a, b) for i, a in enumerate(own) for b in list(own)[i + 1 :]]
    labels: set[str] = set()
    for number, other in enumerate(against):
        label = Path(other).name or f"against{number}"
        label = f"{label}#{number}" if label in labels else label
        labels.add(label)
        for name, rows in read_splits(other).items():
            if name == TRAIN:
                continue
            splits[f"{label}:{name}"] = rows
            if TRAIN in own:
                pairs.append((TRAIN, f"{label}:{name}"))
    if testsets is not None and TRAIN in own:
        splits[TESTSETS] = testset_rows(testsets)
        pairs.append((TRAIN, TESTSETS))
    report = check_leakage(splits, pairs=pairs, limit=limit)
    report["checked"] = {name: len(rows) for name, rows in splits.items()}
    return report


def check_training_sets(cfg: Any, *, testsets: str | Path | None = None) -> dict[str, Any]:
    """Leaks of the training data from a config (``cfg.data.prepared_dir`` +
    ``extra_prepared``).

    Training rows are each directory's ``train``; they are checked against the held-out splits
    of all directories and against ``testsets``; the main directory's held-out splits are
    checked against each other. Report names: main directory splits as is, those of additional
    directory ``i`` as ``extra<i>:<split>``.
    """
    data = cfg.data
    base = read_splits(data.prepared_dir)
    splits: dict[str, Sequence[Mapping[str, Any]]] = dict(base)
    trains = [TRAIN] if TRAIN in base else []
    held = _held_out(base)
    for number, extra in enumerate(data.extra_prepared):
        for name, rows in read_splits(extra).items():
            label = f"extra{number}:{name}"
            splits[label] = rows
            (trains if name == TRAIN else held).append(label)
    pairs = [(a, b) for a in trains for b in held]
    pairs += [(a, b) for i, a in enumerate(_held_out(base)) for b in _held_out(base)[i + 1 :]]
    if testsets is not None:
        splits[TESTSETS] = testset_rows(testsets)
        pairs += [(name, TESTSETS) for name in trains]
    return check_leakage(splits, pairs=pairs)


def summary(report: Mapping[str, Any]) -> str:
    if not report.get("leaks"):
        return "no leaks"
    return f"leaks: {dict(report['pairs'])}"


def enforce(
    report: Mapping[str, Any],
    mode: str,
    what: str = "dataset",
    log: Callable[[str], None] | None = None,
) -> None:
    """Apply the ``data.leakage`` mode: ``error`` raises ``ValueError``, ``warn`` logs a line."""
    if mode not in MODES:
        raise ValueError(f"data.leakage: {mode!r}; allowed {MODES}")
    if mode == "ignore" or not report.get("leaks"):
        return
    examples = json.dumps(list(report.get("examples", []))[:5], ensure_ascii=False)
    message = f"{what}: {summary(report)}; examples: {examples}"
    if mode == "error":
        raise ValueError(message + " (split by group_id/text or set data.leakage=warn)")
    if log is not None:
        log("WARNING, " + message)
