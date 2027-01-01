"""Warm start with growing vocabularies: a base model on a larger set of languages."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ..config import DEFAULT_LANGUAGES, Config
from ..symbols import (
    CHARS,
    LANGUAGES,
    PHONES,
    PHONOLOGIES,
    SYMBOLS,
    inventory,
    language_count,
)
from ..types import Stats

# weight key → name table; rows are per symbol/letter, columns are per feature
TABLE_ROWS: dict[str, str] = {
    "embedding.tokens.weight": "symbols",
    "accentor.embed.weight": "chars",
}
TABLE_COLUMNS: dict[str, str] = {"embedding.art_proj.weight": "art"}
# Donors of new rows come from language phonologies (``Phonology.phone_donors``,
# ``letter_donors``).
PHONE_DONORS: dict[str, tuple[str, ...]] = {
    phone: donors for item in PHONOLOGIES for phone, donors in item.phone_donors.items()
}
LETTER_DONORS: dict[str, str] = {
    letter: donor for item in PHONOLOGIES for letter, donor in item.letter_donors.items()
}


def current_tables(languages: Sequence[str] | None = None) -> dict[str, tuple[str, ...]]:
    """Row and column names of the tables of a model with ``languages`` (the first languages
    of the inventory; ``None`` is the default set)."""
    return prefix_tables(language_count(None if languages is None else tuple(languages)))


def prefix_tables(count: int) -> dict[str, tuple[str, ...]]:
    """Inventory of the first ``count`` languages (as it was before later ones were appended)."""
    from ..frontend.features import ART_FEATURES

    later = PHONOLOGIES[count:]
    symbols = {s for item in later for s in (*item.phones, *item.fillers)}
    letters = {c for item in later for c in item.letters}
    features = {name for item in later for name in item.new_features}
    return {
        "symbols": tuple(s for s in SYMBOLS if s not in symbols),
        "chars": tuple(c for c in CHARS if c not in letters),
        "art": tuple(f for f in ART_FEATURES if f not in features),
    }


def legacy_tables() -> dict[str, tuple[str, ...]]:
    """Inventory of the first language only: the same tables without the other languages' tails."""
    return prefix_tables(1)


def saved_tables(meta: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    """Checkpoint name tables: ``meta["tables"]`` or a known inventory matched by size."""
    if "tables" in meta:
        return {kind: tuple(names) for kind, names in meta["tables"].items()}
    sizes = (int(model["vocab_size"]), int(model["n_chars"]), int(model["n_art"]))
    for tables in (prefix_tables(n) for n in range(len(PHONOLOGIES), 0, -1)):
        if sizes == (len(tables["symbols"]), len(tables["chars"]), len(tables["art"])):
            return tables
    raise ValueError(
        f"unknown checkpoint inventory (symbols, letters, features) = {sizes}: no row names "
        "in meta.json or among known versions"
    )


def checkpoint_languages(meta: Mapping[str, Any], model: Mapping[str, Any]) -> tuple[str, ...]:
    """Model languages of a checkpoint: from the config, from ``meta``, or by the tables in
    ``meta["tables"]``; checkpoints predating name tables get ``DEFAULT_LANGUAGES`` (they grow
    to them by name)."""
    if model.get("languages"):
        return tuple(model["languages"])
    if meta.get("languages"):
        return tuple(meta["languages"])
    if "tables" in meta:
        tables = saved_tables(meta, model)
        # the shortest match: a language without phonemes of its own (``ptpt``) does not change
        # the tables, and a checkpoint without ``languages`` predates it
        for count in range(1, len(PHONOLOGIES) + 1):
            if prefix_tables(count) == tables:
                return LANGUAGES[:count]
    return DEFAULT_LANGUAGES


@dataclass
class Base:
    """Base model checkpoint read without building the model: weights may have the old size."""

    weights: dict[str, Tensor]
    cfg: Config  # vocabulary sizes already set to the current ones
    stats: Stats
    meta: dict[str, Any]
    tables: dict[str, tuple[str, ...]]
    state: dict[str, Any] | None = None  # base model train.pt, if any (discriminators)
    target: dict[str, tuple[str, ...]] | None = None  # tables of the new model

    @property
    def grows(self) -> bool:
        return self.tables != (self.target or current_tables(self.cfg.model.languages))


def read_base(source: str | Path, languages: Sequence[str] | None = None) -> Base:
    """Read a checkpoint for ``--init-from`` for a model with ``languages`` (by default the
    base model's languages). The frontend contract is checked strictly if the inventory is the
    same; when the inventory grows the fingerprint differs by definition, so only a warning."""
    from safetensors.torch import load_file

    from .. import checkpoint
    from ..frontend.fingerprint import check

    path = Path(source)
    if not (path / checkpoint.META).is_file():
        raise FileNotFoundError(
            f"{path}: no {checkpoint.META}: the checkpoint is missing or incomplete"
        )
    meta: dict[str, Any] = json.loads((path / checkpoint.META).read_text(encoding="utf-8"))
    if meta.get("format") != checkpoint.FORMAT:
        raise ValueError(f"{path}: checkpoint format {meta.get('format')!r}")
    raw = json.loads((path / checkpoint.CONFIG).read_text(encoding="utf-8"))
    tables = saved_tables(meta, raw["model"])
    target_languages = tuple(languages or checkpoint_languages(meta, raw["model"]))
    target = current_tables(target_languages)
    grows = tables != target
    check(
        meta,
        str(path),
        allow_mismatch=grows,
        hint="same inventory, but tokens mean something else: a base with this frontend is needed",
        stacklevel=2,
    )
    size = inventory(target_languages)
    raw["model"] |= {
        "languages": list(target_languages),
        "vocab_size": size.vocab_size,
        "n_chars": size.n_chars,
        "n_art": size.n_art,
    }
    cfg = Config.from_dict(raw)
    stats = Stats.from_dict(json.loads((path / checkpoint.STATS).read_text(encoding="utf-8")))
    weights = load_file(str(path / checkpoint.WEIGHTS), device="cpu")
    return Base(weights, cfg, stats, meta, tables, target=target)


def phone_donors(
    phone: str, known: Sequence[str], features: Sequence[str] | None = None
) -> list[str]:
    """Phonemes from ``known`` closest to ``phone`` in articulatory features (Hamming distance
    over ``features`` the base model knew; by default those shared by all languages)."""
    from ..frontend.features import ART_FEATURES, BASE_FEATURES, articulatory_table
    from ..symbols import SYMBOL_TO_ID

    table = articulatory_table()
    allowed = set(BASE_FEATURES if features is None else features)
    columns = [i for i, name in enumerate(ART_FEATURES) if name in allowed]
    target = table[SYMBOL_TO_ID[phone], columns]
    candidates = [name for name in known if name in PHONES and name != phone]
    distance = {
        name: int(np.abs(table[SYMBOL_TO_ID[name], columns] - target).sum()) for name in candidates
    }
    best = min(distance.values())
    return sorted(name for name, value in distance.items() if value == best)


def _rows(
    table: Tensor,
    old: Sequence[str],
    new: Sequence[str],
    kind: str,
    features: Sequence[str] | None = None,
) -> tuple[Tensor, dict]:
    if table.shape[0] != len(old):
        raise ValueError(f"{kind}: {table.shape[0]} rows but {len(old)} names")
    index = {name: i for i, name in enumerate(old)}
    rows: list[Tensor] = []
    plan: dict[str, list[str]] = {}
    for name in new:
        if name in index:
            rows.append(table[index[name]])
            continue
        if kind == "symbols" and all(d in index for d in PHONE_DONORS.get(name, ("",))):
            donors = list(PHONE_DONORS[name])
        elif kind == "symbols" and name in PHONES:
            donors = phone_donors(name, old, features)
        elif kind == "chars" and LETTER_DONORS.get(name) in index:
            donors = [LETTER_DONORS[name]]
        else:
            donors = []
        plan[name] = donors
        if donors:
            rows.append(table[[index[d] for d in donors]].mean(dim=0))
        else:
            rows.append(torch.zeros_like(table[0]))
    return torch.stack(rows).clone(), plan


def _columns(table: Tensor, old: Sequence[str], new: Sequence[str]) -> tuple[Tensor, list[str]]:
    if table.shape[1] != len(old):
        raise ValueError(f"features: {table.shape[1]} columns but {len(old)} names")
    index = {name: i for i, name in enumerate(old)}
    out = table.new_zeros(table.shape[0], len(new))
    for j, name in enumerate(new):
        if name in index:
            out[:, j] = table[:, index[name]]
    return out, [name for name in new if name not in index]


def grow_state(
    weights: Mapping[str, Tensor],
    old: Mapping[str, Sequence[str]],
    new: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """Base model weights with inventory tables ``old`` → for inventory ``new`` (by default all
    languages).

    Returns the new weights and a report: new name → donors (``symbols``, ``chars``), new
    features (``art``), and names that disappeared (``dropped``).
    """
    target = dict(new or current_tables())
    out = dict(weights)
    report: dict[str, Any] = {"symbols": {}, "chars": {}, "art": [], "dropped": {}}
    for key, kind in TABLE_ROWS.items():
        if key in weights:
            out[key], report[kind] = _rows(
                weights[key], old[kind], target[kind], kind, old.get("art")
            )
    for key, kind in TABLE_COLUMNS.items():
        if key in weights:
            out[key], report[kind] = _columns(weights[key], old[kind], target[kind])
    for kind in ("symbols", "chars", "art"):
        lost = [name for name in old[kind] if name not in target[kind]]
        if lost:
            report["dropped"][kind] = lost
    if report["dropped"]:
        warnings.warn(f"the new model lacks base rows: {report['dropped']}", stacklevel=2)
    return out, report


def extend_speakers(base: Sequence[str], wanted: Sequence[str]) -> tuple[str, ...]:
    """Base model speakers (in its order) plus new ones from ``wanted``: no base voice is lost."""
    return (*base, *(name for name in wanted if name not in base))
