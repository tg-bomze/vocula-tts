"""Model checkpoint: a directory of four files."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .config import Config
from .model.vocula import TRAIN_ONLY, Vocula
from .types import Stats

FORMAT = 1
WEIGHTS = "model.safetensors"
CONFIG = "config.json"
STATS = "stats.json"
META = "meta.json"


def _train_only(key: str) -> bool:
    return key.split(".", 1)[0] in TRAIN_ONLY


def _write(path: Path, text: str) -> None:
    """Write via a temporary file: an interrupted save does not corrupt the previous checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save(
    path_dir: str | Path,
    model: Vocula,
    cfg: Config,
    stats: Stats,
    *,
    step: int,
    extra: Mapping[str, Any] | None = None,
    deploy: bool = False,
    state: Mapping[str, Tensor] | None = None,
) -> Path:
    """Save a checkpoint to the ``path_dir`` directory and return its path.

    ``state`` — weights to use instead of ``model.state_dict()`` (e.g. EMA), with the same keys;
    ``deploy=True`` — without training-only modules; ``extra`` — any JSON-compatible
    information (metrics, tempo calibration). ``meta.json`` is written last: a directory
    without it is an incomplete checkpoint.
    """
    from safetensors.torch import save_file

    from .frontend.fingerprint import stamp
    from .train.grow import current_tables

    if cfg.model != model.cfg.model or cfg.audio != model.cfg.audio:
        raise ValueError("cfg does not match the model: the model and audio sections must be equal")
    tables = current_tables(cfg.model.languages)
    reference = model.state_dict()
    weights = dict(reference if state is None else state)
    if set(weights) != set(reference):
        diff = sorted(set(weights) ^ set(reference))
        raise ValueError(f"state keys do not match the model: {diff[:5]}")
    if deploy:
        weights = {key: value for key, value in weights.items() if not _train_only(key)}
    tensors = {key: value.detach().to("cpu").contiguous() for key, value in weights.items()}

    target = Path(path_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / META).unlink(missing_ok=True)
    tmp = target / (WEIGHTS + ".tmp")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    os.replace(tmp, target / WEIGHTS)
    _write(target / CONFIG, cfg.to_json() + "\n")
    _write(target / STATS, json.dumps(stats.to_dict(), ensure_ascii=False, indent=2) + "\n")
    meta = {
        "format": FORMAT,
        "name": cfg.name,
        "step": int(step),
        **stamp(cfg.model.languages),
        "deploy": bool(deploy) or model.mel_head is None,
        "params": sum(v.numel() for k, v in model.named_parameters() if not _train_only(k)),
        # row and column names of the vocabulary tables: --init-from grows by them (train.grow)
        "tables": {kind: list(names) for kind, names in tables.items()},
        "extra": dict(extra or {}),
    }
    _write(target / META, json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return target


def text_language(path_dir: str | Path) -> tuple[str, tuple[str, ...]]:
    """Text language and languages of a saved model (``model.language``, ``model.languages``)
    without loading it."""
    from .train.grow import checkpoint_languages

    source = Path(path_dir)
    meta = json.loads((source / META).read_text(encoding="utf-8"))
    model = json.loads((source / CONFIG).read_text(encoding="utf-8"))["model"]
    return str(model.get("language", "auto")), checkpoint_languages(meta, model)


def load(
    path_dir: str | Path,
    device: str | torch.device = "cpu",
    *,
    allow_frontend_mismatch: bool = False,
    deploy: bool | None = None,
) -> tuple[Vocula, Config, Stats, dict[str, Any]]:
    """Load a checkpoint: ``(model, cfg, stats, meta)``; the model is in ``eval`` mode on ``device``

    If the frontend token contract in the checkpoint differs from the current one, it is a
    ``ValueError``; ``allow_frontend_mismatch=True`` turns the error into a warning (at your own
    risk: tokens may mean something else). Changed frontend code with the same contract is a
    warning.

    The model knows the first languages of the inventory (``model.languages``; for old checkpoints,
    from the ``meta.json`` tables); languages appended later do not change it. A Russian
    checkpoint from before Kazakh (``train.grow.legacy_tables``) loads with vocabulary tables
    grown by name (``grow_state``): old rows bit for bit, the new feature column is zeros, so
    Russian text goes through the same weights. The frontend fingerprint of such a checkpoint
    differs by definition — only a warning.
    ``deploy``: ``None`` — as saved, ``True`` — drop training modules, ``False``
    — require a full checkpoint (to resume training).
    """
    from safetensors.torch import load_file

    from .frontend.fingerprint import check

    source = Path(path_dir)
    if not (source / META).is_file():
        raise FileNotFoundError(f"{source}: no {META}: the checkpoint is missing or incomplete")
    from .train.grow import checkpoint_languages, current_tables, grow_state, saved_tables

    meta: dict[str, Any] = json.loads((source / META).read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT:
        raise ValueError(f"{source}: checkpoint format {meta.get('format')!r}, expected {FORMAT}")
    raw = json.loads((source / CONFIG).read_text(encoding="utf-8"))
    tables = saved_tables(meta, raw["model"])
    languages = checkpoint_languages(meta, raw["model"])
    current = current_tables(languages)
    grows = tables != current
    check(
        meta,
        str(source),
        allow_mismatch=allow_frontend_mismatch or grows,
        hint="allow_frontend_mismatch=True to load anyway",
        stacklevel=2,
    )
    if grows:  # vocabulary sizes are the current ones: the tables are grown below
        raw["model"] |= {
            "languages": list(languages),
            "vocab_size": len(current["symbols"]),
            "n_chars": len(current["chars"]),
            "n_art": len(current["art"]),
        }
    cfg = Config.from_dict(raw)
    stats = Stats.from_dict(json.loads((source / STATS).read_text(encoding="utf-8")))
    stored = bool(meta.get("deploy", False))
    if deploy is False and stored:
        raise ValueError(f"{source}: a release checkpoint, it has no training modules")
    as_deploy = stored if deploy is None else deploy
    weights = load_file(str(source / WEIGHTS), device="cpu")
    if grows:
        weights, _ = grow_state(weights, tables, current)
    if as_deploy:
        weights = {key: value for key, value in weights.items() if not _train_only(key)}
    model = Vocula(cfg, stats, deploy=as_deploy)
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    return model, cfg, stats, meta
