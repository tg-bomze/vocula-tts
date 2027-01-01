"""Datasets in the standard Hugging Face format: the input of ``vocula-prepare``."""

from __future__ import annotations

import contextlib
import csv
import json
import re
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import DataConfig

# Standard columns and their synonyms in popular datasets (the first one found wins).
ALIASES: dict[str, tuple[str, ...]] = {
    "audio": ("audio",),
    "text": ("text", "transcription", "sentence", "normalized_text"),
    "text_stressed": ("text_stressed",),
    "speaker": ("speaker", "speaker_id", "voice_id", "voice", "client_id"),
    "id": ("id", "utterance_id", "utt_id", "file_id"),
    "group_id": ("group_id", "text_id"),
    "lang": ("lang", "language", "locale"),
}
STANDARD: tuple[str, ...] = (
    "audio",
    "text",
    "text_stressed",
    "speaker",
    "id",
    "group_id",
    "lang",
    "kind",
    "category",
    "stress_check",
    "normalized_cer",
)
# Split keywords in file and directory names (as in datasets).
SPLIT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "train": ("train", "training"),
    "validation": ("validation", "valid", "dev", "val"),
    "test": ("test", "testing", "eval", "evaluation"),
}
METADATA_NAMES: tuple[str, ...] = ("metadata.csv", "metadata.jsonl", "metadata.parquet")
DEFAULT_CONFIG = "default"
BATCH_ROWS = 32  # rows per parquet read batch: memory is bounded by the batch, not the file
DOWNLOAD_METADATA = Path(".cache/huggingface/download")
_SEP = r"[-._ 0-9]"
_HUB_ID = re.compile(r"[\w.-]+/[\w.-]+")


@dataclass(frozen=True)
class SplitRef:
    """A dataset split: config and split name within it."""

    config: str
    split: str

    @classmethod
    def parse(cls, spec: str) -> SplitRef:
        """``"test"`` -> (default config, test); ``"homographs:test"`` -> (homographs, test)."""
        config, _, split = spec.strip().rpartition(":")
        if not split:
            raise ValueError(f"dataset split: {spec!r}")
        return cls(config or DEFAULT_CONFIG, split)

    def __str__(self) -> str:
        return self.split if self.config == DEFAULT_CONFIG else f"{self.config}:{self.split}"


def is_hub_id(dataset: str) -> bool:
    """``owner/name`` with no such local directory is a Hub repository."""
    return bool(_HUB_ID.fullmatch(dataset)) and not Path(dataset).exists()


def default_raw_dir(dataset: str) -> Path:
    return Path("data/raw") / dataset.rstrip("/").split("/")[-1]


# ============================================================================================
# Configs and split files
# ============================================================================================


def read_card(path: Path) -> dict[str, Any]:
    """YAML header of the dataset card (``README.md``); an empty dict if there is none."""
    import yaml

    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    match = re.match(r"---\s*\n(.*?)\n---\s*(\n|$)", text, re.DOTALL)
    if not match:
        return {}
    data = yaml.safe_load(match.group(1)) or {}
    return data if isinstance(data, dict) else {}


def _patterns(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def card_configs(card: Mapping[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Card configs: name -> split -> file patterns. The default config is the first one."""
    configs: dict[str, dict[str, list[str]]] = {}
    entries = card.get("configs") or []
    ordered = sorted(entries, key=lambda e: not (isinstance(e, dict) and e.get("default")))
    for entry in ordered:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("config_name") or DEFAULT_CONFIG)
        files = entry.get("data_files")
        splits: dict[str, list[str]] = {}
        if isinstance(files, dict):
            splits = {str(k): _patterns(v) for k, v in files.items()}
        elif isinstance(files, list) and files and all(isinstance(f, dict) for f in files):
            for item in files:
                splits.setdefault(str(item.get("split") or "train"), []).extend(
                    _patterns(item.get("path"))
                )
        elif files is not None:
            splits = {"train": _patterns(files)}
        if splits:
            configs[name] = splits
    return configs


def split_of(relative: str) -> str:
    """Split of a file by name (``datasets`` rules): a keyword in a directory or file name,
    delimited by ``-._``, a space or a digit; otherwise ``train``."""
    parts = relative.split("/")
    for split, keywords in SPLIT_KEYWORDS.items():
        for keyword in keywords:
            pattern = re.compile(rf"(^|{_SEP}){keyword}({_SEP}|$)")
            if any(pattern.search(part) for part in parts):
                return split
    return "train"


def _data_file(relative: str) -> bool:
    name = relative.rsplit("/", 1)[-1]
    if relative.startswith(".") or "/." in relative:
        return False
    return name.endswith(".parquet") or name in METADATA_NAMES


def layout(files: Sequence[str], card: Mapping[str, Any]) -> dict[str, dict[str, list[str]]]:
    """Dataset configs: from the card, or without one a single config from ``files`` names.

    In AudioFolder the data files are only the metadata: parquet files next to them are not
    read.
    """
    configs = card_configs(card)
    if configs:
        return configs
    data = [path for path in files if _data_file(path)]
    if any(path.rsplit("/", 1)[-1] in METADATA_NAMES for path in data):
        data = [path for path in data if path.rsplit("/", 1)[-1] in METADATA_NAMES]
    splits: dict[str, list[str]] = {}
    for path in sorted(data):
        splits.setdefault(split_of(path), []).append(path)
    return {DEFAULT_CONFIG: splits} if splits else {}


def _config_name(configs: Mapping[str, Any], name: str) -> str:
    """``default`` means the first config when the dataset has no config with this name."""
    if name == DEFAULT_CONFIG and name not in configs:
        return next(iter(configs), name)
    return name


def _glob(root: Path, pattern: str) -> list[Path]:
    pattern = pattern.lstrip("/")
    if not any(char in pattern for char in "*?["):
        path = root / pattern
        return [path] if path.is_file() else []
    return [path for path in root.glob(pattern) if path.is_file()]


# ============================================================================================
# Dataset
# ============================================================================================


@dataclass
class Source:
    """An open dataset: local root, configs and column mapping.

    ``columns`` maps a standard name to a dataset column name (on top of ``ALIASES``).
    """

    root: Path
    configs: dict[str, dict[str, list[str]]]
    columns: dict[str, str] = field(default_factory=dict)
    name: str = ""

    # --- splits ---
    def splits(self) -> list[SplitRef]:
        return [SplitRef(config, split) for config, s in self.configs.items() for split in s]

    def has(self, ref: SplitRef | str) -> bool:
        ref = SplitRef.parse(ref) if isinstance(ref, str) else ref
        return bool(self.files(ref, missing_ok=True))

    def files(self, ref: SplitRef | str, *, missing_ok: bool = False) -> list[Path]:
        """Local data files of a split in order (``FileNotFoundError`` if there is no split)."""
        ref = SplitRef.parse(ref) if isinstance(ref, str) else ref
        patterns = self.configs.get(_config_name(self.configs, ref.config), {}).get(ref.split, [])
        found = sorted({path for pattern in patterns for path in _glob(self.root, pattern)})
        if not found and not missing_ok:
            have = ", ".join(map(str, self.splits())) or "nothing"
            raise FileNotFoundError(f"{self.name or self.root}: no split {ref}; has {have}")
        return found

    # --- columns ---
    def column(self, name: str, present: Sequence[str]) -> str | None:
        """Dataset column for a standard (or any) name ``name``; ``None`` if absent."""
        if name in self.columns:
            wanted = self.columns[name]
            return wanted if wanted in present else None
        for candidate in ALIASES.get(name, (name,)):
            if candidate in present:
                return candidate
        return None

    def mapping(self, present: Sequence[str], names: Sequence[str] | None) -> dict[str, str]:
        """Row name -> file column. Without ``names``, all columns with synonyms renamed."""
        if names is not None:
            found = {name: self.column(name, present) for name in names}
            return {name: column for name, column in found.items() if column is not None}
        out: dict[str, str] = {}
        taken: set[str] = set()
        for name in (*STANDARD, *ALIASES):
            column = self.column(name, present)
            if column is not None and column not in taken and name not in out:
                out[name] = column
                taken.add(column)
        for column in present:
            if column not in taken and column not in out:
                out[column] = column
        return out

    # --- rows ---
    def rows(
        self,
        split: SplitRef | str,
        voices: Sequence[str] | None = None,
        *,
        columns: Sequence[str] | None = None,
        audio: str = "bytes",
        default_speaker: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream split rows with standard column names.

        ``audio``: ``"bytes"`` gives ``row["audio"]`` = audio bytes or a file path (decode in
        worker processes); ``"decode"`` gives ``row["wave"]`` (mono float32) and
        ``row["sample_rate"]``; ``"skip"`` does not read audio. ``columns`` are the needed
        columns (all by default); ``audio`` is added automatically if audio is needed.
        ``voices`` keeps only these speakers; for a dataset without a speaker column the
        speaker is ``default_speaker`` (``voices[0]`` by default). ``id`` is always present:
        the ``id`` column, otherwise ``file_name`` without extension in AudioFolder and
        ``<split>-<number>`` in parquet (the row number within the split before the speaker
        filter, the same with or without reading audio).
        """
        ref = SplitRef.parse(split) if isinstance(split, str) else split
        keep = None if voices is None else set(voices)
        fallback = default_speaker or (voices[0] if voices else None)
        wanted = None if columns is None else list(columns)
        if wanted is not None:
            for name in ("id", "speaker"):
                if name not in wanted:
                    wanted.append(name)
            if audio != "skip" and "audio" not in wanted:
                wanted.append("audio")
        index = 0
        for path in self.files(ref):
            for row in self._read(path, wanted, audio != "skip"):
                row_id = row.get("id")
                if row_id in (None, ""):
                    source = row.get("_path")
                    row_id = Path(source).with_suffix("").as_posix() if source else ""
                row["id"] = str(row_id or f"{ref.split}-{index:06d}")
                index += 1
                speaker = row.get("speaker")
                row["speaker"] = str(speaker) if speaker not in (None, "") else fallback
                row.pop("_path", None)
                if keep is not None and row["speaker"] not in keep:
                    continue
                if audio == "skip":
                    row.pop("audio", None)
                elif audio == "decode":
                    from .features import decode_audio

                    row["wave"], row["sample_rate"] = decode_audio(row.pop("audio"))
                if wanted is not None:
                    extra = ("wave", "sample_rate")
                    row = {k: v for k, v in row.items() if k in wanted or k in extra}
                yield row

    def _read(
        self, path: Path, wanted: Sequence[str] | None, with_audio: bool
    ) -> Iterator[dict[str, Any]]:
        if path.name in METADATA_NAMES:
            yield from self._read_folder(path, wanted, with_audio)
        else:
            yield from self._read_parquet(path, wanted, with_audio)

    def _read_parquet(
        self, path: Path, wanted: Sequence[str] | None, with_audio: bool
    ) -> Iterator[dict[str, Any]]:
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        try:
            present = list(parquet.schema_arrow.names)
            names = self.mapping(present, wanted)
            if not with_audio:
                names.pop("audio", None)
            reads = sorted(set(names.values()))
            for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=reads):
                table = {name: batch.column(name).to_pylist() for name in batch.schema.names}
                for i in range(batch.num_rows):
                    row = {key: table[column][i] for key, column in names.items()}
                    if "audio" in row:
                        row["audio"] = _audio_value(row["audio"], path.parent)
                    yield row
        finally:
            parquet.close()

    def _read_folder(
        self, path: Path, wanted: Sequence[str] | None, with_audio: bool
    ) -> Iterator[dict[str, Any]]:
        records = read_records(path)
        present = list(dict.fromkeys(k for record in records for k in record))
        if "file_name" not in present:
            raise ValueError(f"{path}: AudioFolder metadata has no file_name column")
        names = self.mapping([c for c in present if c != "file_name"], wanted)
        names.pop("audio", None)
        for record in records:
            row = {key: record.get(column) for key, column in names.items()}
            relative = str(record.get("file_name") or "")
            if not relative:
                raise ValueError(f"{path}: empty file_name")
            row["_path"] = relative
            if with_audio:
                row["audio"] = str(path.parent / relative)
            yield row


def _audio_value(value: Any, base: Path) -> bytes | str:
    """Audio of a parquet row -> bytes or a file path (relative to the file's directory)."""
    if isinstance(value, dict):
        data, name = value.get("bytes"), value.get("path")
        if data:
            return bytes(data)
        if name:
            return name if Path(name).is_absolute() else str(base / name)
        raise ValueError("empty audio in the row")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str) and value:
        return value if Path(value).is_absolute() else str(base / value)
    raise ValueError(f"audio column: unexpected value {type(value).__name__}")


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Rows of ``metadata.csv`` (with a header), ``.jsonl`` or ``.parquet`` as dicts."""
    source = Path(path)
    if source.suffix == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as handle:
            return [
                {k.strip(): (v or "").strip() for k, v in row.items() if k}
                for row in csv.DictReader(handle)
            ]
    if source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if source.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(source).to_pylist()
    raise ValueError(f"metadata must be .csv, .jsonl or .parquet, not {source.suffix!r}")


# ============================================================================================
# Opening and downloading
# ============================================================================================


def local_files(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(root).parts
    )


def open_dataset(
    dataset: str | Path,
    *,
    columns: Mapping[str, str] | None = None,
    raw_dir: str | Path | None = None,
    revision: str = "",
    download: bool = False,
    splits: Sequence[SplitRef | str] | None = None,
) -> Source:
    """Open a dataset: a local directory or a Hub id.

    A Hub dataset is read from ``raw_dir``; ``download=True`` fetches the files of ``splits``
    (all splits by default) at ``revision`` into it. A repeated download fetches nothing again:
    ``snapshot_download`` checks the files against the metadata in ``raw_dir/.cache``.
    """
    name = str(dataset)
    hub = is_hub_id(name)
    root = Path(raw_dir or default_raw_dir(name)) if hub else Path(dataset)
    if hub and download:
        _fetch(name, root, revision, splits)
    if not root.is_dir():
        hint = " (download it: vocula-prepare does it itself)" if hub else ""
        raise FileNotFoundError(f"no dataset directory {root}{hint}")
    card = read_card(root / "README.md")
    configs = layout(local_files(root), card)
    if not card_configs(card):
        for split, files in configs.get(DEFAULT_CONFIG, {}).items():
            folders = sorted({path.rsplit("/", 1)[0] if "/" in path else "." for path in files})
            if len(folders) > 1:
                hint = "; vocula-prepare without --offline fetches the card" if hub else ""
                warnings.warn(
                    f"{root}: no README.md card with configs, and split {split} got "
                    f"files from {', '.join(folders)}{hint}",
                    stacklevel=2,
                )
    return Source(root, configs, dict(columns or {}), name)


def _fetch(repo: str, root: Path, revision: str, splits: Sequence[SplitRef | str] | None) -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.errors import EntryNotFoundError

    rev = revision or None
    root.mkdir(parents=True, exist_ok=True)
    # the card may be missing: then the layout follows file names
    with contextlib.suppress(EntryNotFoundError):
        hf_hub_download(repo, "README.md", repo_type="dataset", revision=rev, local_dir=root)
    configs = card_configs(read_card(root / "README.md"))
    if not configs:
        files = HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
        configs = layout(files, {})
    refs = [SplitRef.parse(s) if isinstance(s, str) else s for s in splits or ()]
    wanted: list[str] = []
    for config, by_split in configs.items():
        for split, patterns in by_split.items():
            if not refs or any(
                _config_name(configs, r.config) == config and r.split == split for r in refs
            ):
                wanted.extend(patterns)
                # AudioFolder: audio lies next to the metadata
                wanted.extend(
                    f"{p.rsplit('/', 1)[0]}/**" if "/" in p else "**"
                    for p in patterns
                    if p.rsplit("/", 1)[-1] in METADATA_NAMES
                )
    if wanted:
        snapshot_download(
            repo_id=repo,
            repo_type="dataset",
            local_dir=str(root),
            allow_patterns=sorted(set(wanted)) + ["README.md"],
            revision=rev,
        )


def open_config(
    data: DataConfig, *, download: bool = False, splits: Sequence[str] | None = None
) -> Source:
    """The config's dataset: ``data.dataset``, ``data.columns``, ``data.raw_dir``, revision."""
    if not data.dataset.strip():
        raise FileNotFoundError(
            "data.dataset is not set: a Hub dataset id or a local directory "
            "(format: docs/training.md)"
        )
    refs = [split_ref(data, name) for name in splits] if splits is not None else None
    return open_dataset(
        data.dataset,
        columns=data.columns,
        raw_dir=data.raw_dir or None,
        revision=data.dataset_revision.strip(),
        download=download,
        splits=refs,
    )


def split_ref(data: DataConfig, name: str) -> SplitRef:
    """Dataset split for the Vocula split ``name`` (``data.splits``, otherwise the same name)."""
    return SplitRef.parse(data.splits.get(name, name))


def local_revision(root: str | Path, files: Sequence[Path]) -> str | None:
    """Revision (commit sha) ``files`` were downloaded from; ``None`` if unknown (a local
    dataset). Files from different revisions are listed comma-separated."""
    base = Path(root)
    found: set[str] = set()
    for path in files:
        try:
            relative = path.relative_to(base).as_posix()
        except ValueError:
            continue
        meta = base / DOWNLOAD_METADATA / f"{relative}.metadata"
        try:
            commit = meta.read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError):
            continue
        if commit:
            found.add(commit)
    return ",".join(sorted(found)) or None
