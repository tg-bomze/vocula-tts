"""Quality control of prepared phrases: the gate, threshold suggestions, outliers within a voice."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import AudioConfig, DataConfig, load_config
from ..symbols import PHONOLOGIES

# DataConfig fields that define the gate (written to manifest['limits']).
LIMIT_FIELDS: tuple[str, ...] = (
    "max_weak_phone_fraction",
    "min_token_probability",
    "kk_max_weak_phone_fraction",
    "kk_min_token_probability",
    "mix_max_weak_phone_fraction",
    "mix_min_token_probability",
    "max_phone_frames",
    "min_vowel_voiced",
    "min_phones_per_second",
    "max_phones_per_second",
    "max_tokens",
    "max_frames",
    "min_frames",
    "max_edge_ms",
)
# qc metric -> (DataConfig field, direction): "low" rejects below the threshold.
_LIMIT_METRICS: dict[str, tuple[str, str]] = {
    "weak_phone_fraction": ("max_weak_phone_fraction", "high"),
    "token_probability_mean": ("min_token_probability", "low"),
    "max_phone_frames": ("max_phone_frames", "high"),
    "vowel_voiced": ("min_vowel_voiced", "low"),
    "phones_per_second": ("min_phones_per_second", "low"),
}
_VOWELS = frozenset("".join(item.vowel_letters for item in PHONOLOGIES))
_WORD = re.compile(r"[^\W\d_]+")
_FRAME_RATE = AudioConfig().frame_rate

Z_LIMIT = 3.5  # robust z beyond which a phrase is an outlier within its voice
F0_Z_LIMIT = 4.0  # clip's median F0: about an octave from the voice
MIN_ROWS = 10  # with fewer phrases per voice, z is not computed
OUTLIERS = "outliers.txt"


# ============================================================================================
# Gate
# ============================================================================================


def lacks_stress_marks(text: str) -> bool:
    """The "marked" text has no stress mark at all ("+", U+0301, «ё») even though it has a
    word with two or more vowels, so the markup most likely failed."""
    if "+" in text or "́" in text or "ё" in text.lower():
        return False
    return any(sum(char in _VOWELS for char in word) >= 2 for word in _WORD.findall(text.lower()))


def alignment_limits(data: DataConfig, lang: str) -> tuple[float, float]:
    """``(max_weak_phone_fraction, min_token_probability)`` for the phrase language (``lang``
    in metadata): kk and mix have their own, looser ones since the aligner hears Kazakh phonemes
    worse; the others share the common ones."""
    if lang == "kk":
        return data.kk_max_weak_phone_fraction, data.kk_min_token_probability
    if lang == "mix":
        return data.mix_max_weak_phone_fraction, data.mix_min_token_probability
    return data.max_weak_phone_fraction, data.min_token_probability


def check_quality(
    row: Mapping[str, Any], data: DataConfig, frame_rate: float = _FRAME_RATE
) -> list[str]:
    """Rejection reasons for an aligned phrase (empty means accepted)."""
    qc = row["qc"]
    reasons: list[str] = []
    weak, confidence = alignment_limits(data, str(row.get("lang") or ""))
    if qc.get("unknown"):
        reasons.append("unknown_phoneme")
    if qc["weak_phone_fraction"] > weak:
        reasons.append("weak_alignment")
    if qc["token_probability_mean"] < confidence:
        reasons.append("low_confidence")
    if qc["max_phone_frames"] > data.max_phone_frames:
        reasons.append("overlong_phone")
    if qc["vowel_voiced"] is not None and qc["vowel_voiced"] < data.min_vowel_voiced:
        reasons.append("vowels_not_voiced")
    if not data.min_phones_per_second <= qc["phones_per_second"] <= data.max_phones_per_second:
        reasons.append("implausible_rate")
    if not data.min_frames <= row["frames"] <= data.max_frames:
        reasons.append("length")
    if len(row["ids"]) > data.max_tokens:
        reasons.append("too_many_tokens")
    if data.max_edge_ms > 0:
        edge = max(int(qc.get("leading_frames", 0)), int(qc.get("trailing_frames", 0)))
        if edge * 1000.0 / frame_rate > data.max_edge_ms:
            reasons.append("long_edge_silence")
    if row.get("stressed") and lacks_stress_marks(str(row.get("text", ""))):
        reasons.append("no_stress_marks")
    return reasons


def reason_key(reason: str) -> str:
    """Reason without details: "length: 10 frames ..." -> "length"."""
    return reason.split(":", 1)[0].strip() or "unknown"


def reason_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """Rejection counts per reason (a phrase with two reasons counts in both)."""
    counts: Counter[str] = Counter()
    for row in rows:
        for reason in row.get("reasons") or [str(row.get("error", "unknown"))]:
            counts[reason_key(str(reason))] += 1
    return dict(counts.most_common())


# ============================================================================================
# Threshold suggestions
# ============================================================================================


def robust(values: Iterable[float | None]) -> dict[str, float] | None:
    """Median, MAD (in units of normal σ) and percentiles; ``None`` if there is no data."""
    data = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if not data.size:
        return None
    median = float(np.median(data))
    mad = float(np.median(np.abs(data - median))) * 1.4826
    p = np.percentile(data, [1, 5, 10, 90, 95, 99])
    return {
        "count": int(data.size),
        "median": round(median, 4),
        "mad": round(mad, 4),
        **{
            name: round(float(value), 4)
            for name, value in zip(("p01", "p05", "p10", "p90", "p95", "p99"), p, strict=True)
        },
    }


def reject_rate(
    rows: Sequence[Mapping[str, Any]], data: DataConfig, frame_rate: float = _FRAME_RATE
) -> dict[str, float]:
    """Overall and per-reason rejection shares under the ``data`` thresholds."""
    if not rows:
        return {"total": 0.0}
    counts: Counter[str] = Counter()
    rejected = 0
    for row in rows:
        reasons = check_quality(row, data, frame_rate)
        rejected += bool(reasons)
        counts.update(reasons)
    return {
        "total": round(rejected / len(rows), 4),
        **{key: round(value / len(rows), 4) for key, value in sorted(counts.items())},
    }


def suggest_limits(
    rows: Sequence[Mapping[str, Any]],
    data: DataConfig | None = None,
    *,
    spread: float = 3.0,
    frame_rate: float = _FRAME_RATE,
) -> dict[str, Any]:
    """Thresholds from corpus medians: ``median ± spread·MAD``, only loosening ``data``.

    ``rows`` are aligned rows (with ``qc``), accepted and rejected. Result: metric statistics,
    old and suggested thresholds, rejection shares under both, and an overrides line
    ``data.field=value`` for the changed thresholds.
    """
    base = data or DataConfig()
    stats = {
        metric: robust(row["qc"].get(metric) for row in rows)
        for metric in (*_LIMIT_METRICS, "one_frame_phone_fraction", "pause_voiced")
    }
    suggested: dict[str, Any] = {}
    for metric, (name, direction) in _LIMIT_METRICS.items():
        found = stats.get(metric)
        if found is None:
            continue
        default = float(getattr(base, name))
        if direction == "low":
            suggested[name] = min(default, found["median"] - spread * found["mad"])
        else:
            suggested[name] = max(default, found["median"] + spread * found["mad"])
    rate = stats.get("phones_per_second")
    if rate is not None:
        upper = rate["median"] + spread * rate["mad"]
        suggested["max_phones_per_second"] = max(base.max_phones_per_second, upper)
    bounds = {
        "min_token_probability": (0.05, 0.95),
        "max_weak_phone_fraction": (0.0, 0.6),
        "min_vowel_voiced": (0.0, 1.0),
    }
    for name, (low, high) in bounds.items():
        if name in suggested:
            suggested[name] = float(np.clip(suggested[name], low, high))
    if "min_phones_per_second" in suggested:
        suggested["min_phones_per_second"] = max(1.0, suggested["min_phones_per_second"])
    if "max_phone_frames" in suggested:
        suggested["max_phone_frames"] = round(min(300.0, suggested["max_phone_frames"]))
    suggested = {
        key: round(value, 4) if isinstance(value, float) else value
        for key, value in suggested.items()
    }
    limits = replace(base, **suggested)
    changed = {key: value for key, value in suggested.items() if value != getattr(base, key)}
    return {
        "count": len(rows),
        "spread": spread,
        "stats": stats,
        "default": {key: getattr(base, key) for key in LIMIT_FIELDS},
        "suggested": {key: getattr(limits, key) for key in LIMIT_FIELDS},
        "reject_rate_default": reject_rate(rows, base, frame_rate),
        "reject_rate_suggested": reject_rate(rows, limits, frame_rate),
        "overrides": " ".join(f"data.{key}={value}" for key, value in changed.items()),
    }


def load_rows(prepared: str | Path) -> list[dict[str, Any]]:
    """Aligned rows of a directory (splits and ``rejected.jsonl``) that have ``qc``."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(prepared).glob("*.jsonl")):
        if path.name.endswith(".work.jsonl"):
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row.get("qc"), dict) and "token_probability_mean" in row["qc"]:
                rows.append(row)
    return rows


# ============================================================================================
# Outliers within a voice
# ============================================================================================


def robust_z(values: Sequence[float]) -> NDArray[np.float64]:
    """``(x − median) / (1.4826·MAD)``; zeros if there is no spread."""
    data = np.asarray(values, dtype=np.float64)
    if not data.size:
        return data
    median = float(np.median(data))
    mad = float(np.median(np.abs(data - median))) * 1.4826
    if mad <= 1e-12:
        return np.zeros_like(data)
    return (data - median) / mad


def clip_pitch(f0_hz: np.ndarray, voiced: np.ndarray) -> float | None:
    """Median log2 F0 over the clip's voiced frames; ``None`` if there are none."""
    hz = np.asarray(f0_hz, dtype=np.float64)
    mask = (np.asarray(voiced) > 0.5) & (hz > 0)
    return float(np.median(np.log2(hz[mask]))) if mask.any() else None


def _metric(row: Mapping[str, Any], name: str, pitch: Mapping[str, float | None]) -> float | None:
    qc = row.get("qc") or {}
    if name == "rate":
        return qc.get("phones_per_second")
    if name == "loudness":
        return qc.get("speech_level_db")
    if name == "low_snr":
        speech, pause = qc.get("speech_level_db"), qc.get("pause_level_db")
        return None if speech is None or pause is None else float(speech) - float(pause)
    if name == "asr_cer":
        return row.get("normalized_cer")
    return pitch.get(str(row["id"]))


# metric -> (tail direction, default z limit: None means z_limit)
_OUTLIER_METRICS: dict[str, tuple[str, float | None]] = {
    "rate": ("both", None),
    "loudness": ("both", None),
    "low_snr": ("low", None),
    "asr_cer": ("high", None),
    "f0_voice_outlier": ("both", F0_Z_LIMIT),
}


def find_outliers(
    rows: Sequence[Mapping[str, Any]],
    pitch: Mapping[str, float | None] | Callable[[Mapping[str, Any]], float | None],
    *,
    z_limit: float = Z_LIMIT,
    f0_z_limit: float = F0_Z_LIMIT,
    min_rows: int = MIN_ROWS,
) -> dict[str, list[str]]:
    """Reasons by id for phrases that stand out within their voice (``speaker``).

    ``pitch`` is the clip's median log2 F0 by id, or a row function computing it
    (``prepared_pitch``). Voices with fewer than ``min_rows`` phrases are not checked.
    """
    lookup = {str(row["id"]): pitch(row) for row in rows} if callable(pitch) else dict(pitch)
    by_voice: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_voice[str(row.get("speaker", ""))].append(row)
    flags: dict[str, list[str]] = defaultdict(list)
    for group in by_voice.values():
        if len(group) < min_rows:
            continue
        for name, (tail, own) in _OUTLIER_METRICS.items():
            limit = f0_z_limit if own is not None else z_limit
            present = [(row, _metric(row, name, lookup)) for row in group]
            present = [(row, value) for row, value in present if value is not None]
            if len(present) < min_rows:
                continue
            scores = robust_z([float(value) for _, value in present])
            for (row, _), z in zip(present, scores, strict=True):
                if (tail != "low" and z > limit) or (tail != "high" and z < -limit):
                    flags[str(row["id"])].append(name)
    return dict(flags)


def prepared_pitch(root: str | Path) -> Callable[[Mapping[str, Any]], float | None]:
    """Clip's median log2 F0 from its features file (``row['path']`` relative to ``root``)."""
    from .features import load_features

    base = Path(root)

    def pitch(row: Mapping[str, Any]) -> float | None:
        try:
            feats = load_features(base / str(row["path"]), wave=False)
        except (OSError, KeyError, ValueError):
            return None
        return clip_pitch(feats["f0_hz"], feats["voiced"])

    return pitch


def outlier_report(
    flags: Mapping[str, Sequence[str]], checked: int, excluded: int = 0
) -> dict[str, Any]:
    """Outlier summary for ``manifest['outliers']``."""
    counts: Counter[str] = Counter(reason for reasons in flags.values() for reason in reasons)
    return {
        "checked": checked,
        "count": len(flags),
        "by_reason": dict(counts.most_common()),
        "z_limit": Z_LIMIT,
        "f0_z_limit": F0_Z_LIMIT,
        "file": OUTLIERS,
        "excluded": excluded,
    }


def write_ids(path: str | Path, flags: Mapping[str, Sequence[str]]) -> None:
    """Exclusion file: one ``id<TAB>reasons`` per line, ordered by id."""
    lines = [f"{key}\t{','.join(reasons)}\n" for key, reasons in sorted(flags.items())]
    Path(path).write_text("".join(lines), encoding="utf-8")


def read_ids(path: str | Path) -> set[str]:
    """ids from an exclusion file: the first tab-separated field; blank and ``#`` lines skipped."""
    ids: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key = line.split("\t", 1)[0].strip()
        if key and not key.startswith("#"):
            ids.add(key)
    return ids


# ============================================================================================
# Command line
# ============================================================================================


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m vocula.data.qc",
        description="QC threshold hints and outliers within a voice for a prepared directory",
    )
    parser.add_argument("prepared", type=Path, help="vocula-prepare directory")
    parser.add_argument(
        "--config", type=Path, default=None, help="config with the current thresholds"
    )
    parser.add_argument("--spread", type=float, default=3.0, help="thresholds at median ± k·MAD")
    parser.add_argument("--outliers", action="store_true", help="recompute outliers.txt")
    parser.add_argument("--output", type=Path, default=None, help="write a JSON report")
    parser.add_argument("overrides", nargs="*", help="config overrides: data.max_phone_frames=90")
    args = parser.parse_intermixed_args(argv)
    cfg = load_config(args.config, list(args.overrides))
    rows = load_rows(args.prepared)
    report: dict[str, Any] = {
        "prepared": str(args.prepared),
        "limits": suggest_limits(
            rows, cfg.data, spread=args.spread, frame_rate=cfg.audio.frame_rate
        ),
    }
    if args.outliers:
        accepted = [row for row in rows if not row.get("reasons") or row["reasons"] == ["excluded"]]
        train = [row for row in accepted if row.get("split") == "train"] or accepted
        flags = find_outliers(train, prepared_pitch(args.prepared))
        write_ids(args.prepared / OUTLIERS, flags)
        report["outliers"] = outlier_report(flags, len(train))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if report["limits"]["overrides"]:
        print(f"suggested overrides: {report['limits']['overrides']}", file=sys.stderr)


if __name__ == "__main__":
    main()
