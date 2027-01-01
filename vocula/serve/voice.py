"""Service model: the base model and, optionally, a voice adapter on top of it."""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from ..checkpoint import CONFIG, META, STATS, WEIGHTS, load
from ..config import Config
from ..hub import resolve_source
from ..model.vocula import Vocula
from ..train.voice import SPEAKER_TABLES, same_architecture
from ..types import Stats

log = logging.getLogger("vocula.serve")

CALIBRATION = ("dur_scale",)  # voice buffers: fine-tuning duration calibration


@dataclass
class AdapterInfo:
    """What was taken from the adapter and how well its base model matches ours."""

    path: str
    keys: list[str]
    params: int
    compact: bool
    frozen_params: int = 0  # weights outside the adapter checked against the base (full adapter)
    mismatch_params: int = 0  # of these, ones that differ from the base model
    mismatch_tensors: list[str] = field(default_factory=list)
    base_match: bool | None = None  # the adapter was trained on this base (None — unknown)

    @property
    def mismatch(self) -> float:
        return self.mismatch_params / self.frozen_params if self.frozen_params else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "params": self.params,
            "tensors": len(self.keys),
            "compact": self.compact,
            "base_match": self.base_match,
            "base_mismatch": round(self.mismatch, 4) if not self.compact else None,
        }


def _read(path: Path) -> tuple[dict[str, Any], Config, Stats, dict[str, Tensor]]:
    from safetensors.torch import load_file

    from ..frontend.fingerprint import check

    if not (path / META).is_file():
        raise FileNotFoundError(f"{path}: no {META}, not a checkpoint directory")
    meta = json.loads((path / META).read_text(encoding="utf-8"))
    check(meta, str(path), allow_mismatch=False, hint="", stacklevel=3)
    cfg = Config.from_dict(json.loads((path / CONFIG).read_text(encoding="utf-8")))
    stats = Stats.from_dict(json.loads((path / STATS).read_text(encoding="utf-8")))
    return meta, cfg, stats, load_file(str(path / WEIGHTS), device="cpu")


def base_hash(state: dict[str, Tensor], skip: set[str]) -> str:
    """Fingerprint of base model weights outside the adapter: sha256 of names and bytes by name."""
    digest = hashlib.sha256()
    for name in sorted(set(state) - skip):
        value = state[name].detach().cpu().contiguous().reshape(-1)
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes() if value.numel() else b"")
    return digest.hexdigest()


def adapter_keys(
    cfg: Config, weights: dict[str, Tensor], base: dict[str, Tensor], params: set[str]
) -> list[str]:
    """Names of the weights the adapter trained (its ``train.trainable`` / ``train.freeze``)."""
    trainable, freeze = cfg.train.trainable, cfg.train.freeze
    keys = []
    for name, value in weights.items():
        if name not in base or base[name].shape != value.shape:
            keys.append(name)  # voice tables of another length and everything missing in the base
        elif name in SPEAKER_TABLES or name in CALIBRATION:
            keys.append(name)
        elif name not in params:
            continue  # other buffers come from the architecture, not the voice
        elif trainable:
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in trainable):
                keys.append(name)
        elif freeze:
            if not any(name == p or name.startswith(p + ".") for p in freeze):
                keys.append(name)
        else:
            keys.append(name)  # full fine-tuning (voice/full.yaml)
    return keys


def load_model(
    base_path: str | Path, adapter_path: str | Path | None = None, device: str = "cpu"
) -> tuple[Vocula, dict[str, Any], AdapterInfo | None]:
    """Base model and adapter → serving model on ``device``, base ``meta``, adapter info."""
    model, base_cfg, _, base_meta = load(base_path, "cpu", deploy=True)
    if adapter_path is None:
        return model.to(device).eval(), base_meta, None
    path = Path(adapter_path)
    meta, cfg, stats, weights = _read(path)
    if not same_architecture(cfg.model, base_cfg.model):
        raise ValueError(
            f"{path}: adapter architecture does not match the base {base_path} "
            "(different model size or settings)"
        )
    base = model.deploy_state_dict()
    params = {name for name, _ in model.named_parameters()}
    compact = bool(meta.get("adapter"))
    if compact:
        keys = list(meta["adapter"]["keys"])
        missing = [key for key in keys if key not in weights]
        if missing:
            raise ValueError(f"{path}: compact adapter lacks weights {missing[:3]}")
    else:
        keys = adapter_keys(cfg, weights, base, params)
    info = AdapterInfo(
        path=str(path), keys=keys, params=sum(weights[k].numel() for k in keys), compact=compact
    )
    chosen = set(keys)
    if compact:
        saved = meta["adapter"].get("base_hash")
        if saved:
            info.base_match = saved == base_hash(base, chosen)
    else:
        for name, value in weights.items():
            if name in chosen or name not in base:
                continue
            info.frozen_params += value.numel()
            if not torch.equal(value, base[name]):
                info.mismatch_params += value.numel()
                info.mismatch_tensors.append(name)
    state = {name: value for name, value in base.items() if name not in chosen}
    state |= {name: weights[name] for name in keys}
    merged = Vocula(cfg, stats, deploy=True)
    merged.load_state_dict(state, strict=True)
    if not compact:
        info.base_match = info.mismatch_params == 0
    if compact and info.base_match is False:
        log.warning(
            "compact adapter %s was trained on a different base (weight fingerprint does not match "
            "%s): the voice may sound different than in training",
            path, base_path,
        )  # fmt: skip
    if info.mismatch_params:
        log.warning(
            "adapter %s was trained on a different base: %.1f%% of the other weights (%d tensors) "
            "differ from %s; the voice may sound different than in training",
            path, 100 * info.mismatch, len(info.mismatch_tensors), base_path,
        )  # fmt: skip
    return merged.to(device).eval(), base_meta, info


def extract(base_path: str | Path, adapter_path: str | Path, out: str | Path) -> AdapterInfo:
    """Save a compact adapter: adapter weights and its config, ``Stats``, ``meta``."""
    from safetensors.torch import save_file

    model, _, info = load_model(base_path, adapter_path)
    if info is None or info.compact:
        raise ValueError("a full adapter directory is required")
    source, target = Path(adapter_path), Path(out)
    target.mkdir(parents=True, exist_ok=True)
    state = model.deploy_state_dict()
    save_file({key: state[key].contiguous() for key in info.keys}, str(target / WEIGHTS))
    for name in (CONFIG, STATS):
        shutil.copyfile(source / name, target / name)
    meta = json.loads((source / META).read_text(encoding="utf-8"))
    meta["adapter"] = {
        "keys": info.keys,
        "params": info.params,
        "base": str(base_path),
        "base_mismatch": round(info.mismatch, 6),
        "base_hash": base_hash(state, set(info.keys)),
    }
    (target / META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return info


def merge(base_path: str | Path, adapter_path: str | Path, out: str | Path) -> AdapterInfo:
    """Save a standalone checkpoint: the base model with the adapter built in, the adapter's
    voices and ``Stats``. The frontend fingerprint stays the one the adapter was trained with."""
    from ..checkpoint import save

    model, _, info = load_model(base_path, adapter_path)
    if info is None:
        raise ValueError("an adapter directory is required")
    source = json.loads((Path(adapter_path) / META).read_text(encoding="utf-8"))
    extra = dict(source.get("extra") or {})
    extra["merged"] = {
        "base": str(base_path),
        "adapter": str(adapter_path),
        "adapter_params": info.params,
        "base_match": info.base_match,
    }
    target = save(
        out, model, model.cfg, model.stats, step=int(source.get("step", 0)), extra=extra,
        deploy=True,
    )  # fmt: skip
    meta_path = target / META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("frontend", "frontend_full", "languages"):
        if key in source:
            meta[key] = source[key]
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vocula-adapter",
        description="compact voice adapter (only its own weights) or, with --merge, a standalone "
        "checkpoint with the adapter built in",
    )
    parser.add_argument("--base", required=True, help="base: a directory or a Hub repository")
    parser.add_argument(
        "--adapter",
        required=True,
        help="adapter (deploy-ema or compact): a directory or a Hub repository",
    )
    parser.add_argument("--out", required=True, help="where to save the result")
    parser.add_argument(
        "--merge", action="store_true",
        help="build the adapter into the base: one checkpoint with only the adapter's voices",
    )  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    base, adapter = resolve_source(args.base), resolve_source(args.adapter)
    if args.merge:
        info = merge(base, adapter, args.out)
        voices = json.loads((Path(args.out) / STATS).read_text(encoding="utf-8"))["speakers"]
        size = (Path(args.out) / WEIGHTS).stat().st_size / 2**20
        print(
            f"merged checkpoint {args.out}: {size:.2f} MB, voices {voices}, "
            f"adapter {info.params} parameters ({len(info.keys)} tensors)"
        )
        return 0
    info = extract(base, adapter, args.out)
    size = (Path(args.out) / WEIGHTS).stat().st_size / 2**20
    print(
        f"adapter: {info.params} parameters, {len(info.keys)} tensors, {size:.2f} MB; "
        f"other weights differ from the base by {100 * info.mismatch:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
