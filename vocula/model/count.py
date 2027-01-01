"""Parameter accounting and compute estimates per frequency level (CLI ``vocula-params``)."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

from torch import nn

from ..config import Config, load_config
from .layers import SelfAttention, WindowAttention
from .vocula import TRAIN_ONLY, Vocula

# Node name in the table → ``Vocula`` attribute. Order follows the model's forward pass.
NODES: tuple[tuple[str, str], ...] = (
    ("accentor", "accentor"),
    ("embeddings", "embedding"),
    ("encoder", "encoder"),
    ("controls", "controls"),
    ("planner", "planner"),
    ("upsampler", "upsampler"),
    ("decoder", "decoder"),
    ("renderer", "renderer"),
)
# Average rates of the reference Russian speaker: phonemes and syllables per second
# (pauses included).
PHONEME_HZ = 12.0
SYLLABLE_HZ = 5.0
# Typical phrase: sets the cost of full attention and the share of once-per-phrase compute.
PHRASE_SECONDS = 5.0
# Layers computed once per phrase: projections of the AdaLN condition vector.
_PER_PHRASE: frozenset[str] = frozenset({"to_affine", "cond_proj"})
# Planner parts running at the phoneme rate (the rest runs at the unit rate).
_PLANNER_TOKEN: tuple[str, ...] = ("tok_h", "tok_g", "share_out", "micro_out")
# Excitation ops per sample: phase, Dirichlet kernel, hash noise, jitter (order of magnitude).
_EXCITATION_OPS = 16.0


def _numel(module: nn.Module | None) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


def count_parameters(model: Vocula) -> dict[str, Any]:
    """Parameters per node: ``{"nodes": {node: n}, "train_only": {module: n}, "deployed": n,
    "total": n}``. ``deployed`` is what ships (without ``TRAIN_ONLY``)."""
    nodes = {name: _numel(getattr(model, attr)) for name, attr in NODES}
    train_only = {name: _numel(getattr(model, name, None)) for name in TRAIN_ONLY}
    deployed = sum(nodes.values())
    total = _numel(model)
    if total != deployed + sum(train_only.values()):
        raise RuntimeError("Vocula has parameters outside the known nodes: update NODES")
    return {"nodes": nodes, "train_only": train_only, "deployed": deployed, "total": total}


def _macs(module: nn.Module | None, length: float = 0.0) -> tuple[float, float]:
    """Multiplications ``(per position, per phrase)`` in the subtree; ``length`` is the length
    for full attention."""
    position, phrase = 0.0, 0.0
    if module is None:
        return position, phrase
    for name, sub in module.named_modules():
        if isinstance(sub, nn.Linear | nn.Conv1d):
            if _PER_PHRASE & set(name.split(".")):
                phrase += sub.weight.numel()
            else:
                position += sub.weight.numel()
        elif isinstance(sub, WindowAttention):
            position += 2.0 * (2 * sub.window + 1) * sub.qkv.in_features
        elif isinstance(sub, SelfAttention):
            position += 2.0 * length * sub.qkv.in_features
    return position, phrase


def _fft_pair(size: int) -> float:
    """Forward and inverse FFT of a ``size`` window: ~N·log2 N complex multiplications each."""
    return 2.0 * 2.0 * size * math.log2(size)


def estimate_macs(model: Vocula) -> dict[str, Any]:
    """Estimate multiplications per second of speech per frequency level.

    Returns ``{"rows": [{node, level, hz, per_position, macs_per_s}], "levels": {level:
    MAC/s}, "total": MAC/s}``. Levels: ``phrase`` (once per phrase), ``phoneme``, ``syllable``,
    ``frame``, ``sample`` (parameter-free DSP).
    """
    cfg, audio = model.cfg.model, model.cfg.audio
    tokens = PHONEME_HZ * PHRASE_SECONDS
    unit_level = "syllable" if cfg.plan_unit == "syllable" else "phoneme"
    unit_hz = SYLLABLE_HZ if unit_level == "syllable" else PHONEME_HZ
    hz = {
        "phrase": 1.0 / PHRASE_SECONDS,
        "phoneme": PHONEME_HZ,
        "syllable": SYLLABLE_HZ,
        "frame": audio.frame_rate,
        "sample": float(audio.sample_rate),
    }
    rows: list[dict[str, Any]] = []
    once = 0.0

    def add(node: str, level: str, per_position: float) -> None:
        if per_position > 0:
            rows.append(
                {
                    "node": node,
                    "level": level,
                    "hz": hz[level],
                    "per_position": per_position,
                    "macs_per_s": per_position * hz[level],
                }
            )

    # letters run at the phoneme rate: Russian spelling has nearly as many of each
    position, phrase = _macs(model.accentor, tokens)
    add("accentor", "phoneme", position)
    once += phrase

    position, phrase = _macs(model.embedding)
    if model.accentor is not None:
        position += cfg.max_cand * cfg.enc_dim  # mix of K hypotheses with weights P
    add("embeddings", "phoneme", position)
    once += phrase

    position, phrase = _macs(model.encoder)
    add("encoder", "phoneme", position * cfg.enc_passes)  # shared weights, enc_passes passes
    once += phrase * cfg.enc_passes

    once += sum(_macs(model.controls))

    planner = model.planner
    token = sum(_macs(getattr(planner, name))[0] for name in _PLANNER_TOKEN)
    head, _ = _macs(planner.head)
    position, phrase = _macs(planner, unit_hz * PHRASE_SECONDS)
    steps = cfg.cfm_steps if planner.generative else 1
    add("planner", unit_level, position - token - head + head * steps)  # head runs at every step
    add("planner (shares, micro)", "phoneme", token)
    once += phrase

    position, _ = _macs(model.upsampler)
    add("upsampler", "phoneme", position)
    # a frame is a weighted sum of all phoneme states in the phrase, plus the weights
    add("upsampler", "frame", tokens * (cfg.enc_dim + 4.0))

    position, phrase = _macs(model.decoder)
    add("decoder", "frame", position)
    once += phrase

    position, _ = _macs(model.renderer)
    add("renderer (heads)", "frame", position)
    harm = (_fft_pair(audio.harm_win) + 4.0 * audio.harm_bins) / audio.harm_hop
    noise = (_fft_pair(audio.noise_win) + 4.0 * audio.noise_bins) / audio.noise_hop
    add("renderer (DSP)", "sample", harm + noise + _EXCITATION_OPS)

    add("controls + AdaLN condition", "phrase", once)
    levels = {level: 0.0 for level in hz}
    for row in rows:
        levels[row["level"]] += row["macs_per_s"]
    return {"rows": rows, "levels": levels, "total": sum(levels.values())}


def _num(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def format_report(model: Vocula) -> str:
    """Parameter and MAC/s tables as text."""
    params, macs = count_parameters(model), estimate_macs(model)
    deployed = max(params["deployed"], 1)
    lines = [f"config: {model.cfg.name}", "", f"{'node':<28}{'parameters':>12}{'share':>8}"]
    for name, count in params["nodes"].items():
        lines.append(f"{name:<28}{_num(count):>12}{100.0 * count / deployed:>7.1f}%")
    lines.append(f"{'total deployed':<28}{_num(params['deployed']):>12}")
    for name, count in params["train_only"].items():
        lines.append(f"{'training only: ' + name:<28}{_num(count):>12}")
    lines += [
        "",
        f"MAC per second of speech (estimate; phrase {PHRASE_SECONDS:g} s, "
        f"{PHONEME_HZ:g} phonemes/s, {SYLLABLE_HZ:g} syllables/s)",
        f"{'level':<10}{'Hz':>9}  {'node':<28}{'MAC/position':>14}{'MAC/s':>14}",
    ]
    for level in macs["levels"]:
        for row in macs["rows"]:
            if row["level"] == level:
                lines.append(
                    f"{level:<10}{row['hz']:>9.2f}  {row['node']:<28}"
                    f"{_num(row['per_position']):>14}{_num(row['macs_per_s']):>14}"
                )
    lines.append("")
    total = max(macs["total"], 1.0)
    for level, value in macs["levels"].items():
        lines.append(f"{'total ' + level:<28}{_num(value):>14}{100.0 * value / total:>7.1f}%")
    lines.append(f"{'total MAC/s':<28}{_num(macs['total']):>14}")
    return "\n".join(lines)


def build(cfg: Config) -> Vocula:
    """Model from a config with default statistics: counting needs no data."""
    return Vocula(cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vocula-params",
        description="Vocula parameters per node and MAC/s estimate per rate level",
    )
    parser.add_argument("--config", default=None, help="YAML/JSON config (default: the base one)")
    parser.add_argument("--json", action="store_true", help="print JSON instead of a table")
    parser.add_argument("overrides", nargs="*", help="overrides such as model.dec_dim=96")
    args = parser.parse_intermixed_args(argv)
    model = build(load_config(args.config, args.overrides))
    if args.json:
        report = {"params": count_parameters(model), "macs": estimate_macs(model)}
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
