"""Listen to dataset clips: an HTML page with players, text and the data preparation outcome."""

from __future__ import annotations

import argparse
import html
import json
import random
import shutil
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from ..eval.listen import SCRIPT, STYLE
from .source import open_config, open_dataset

PAGE_STYLE = (
    STYLE
    + """
td.n{font-variant-numeric:tabular-nums;color:var(--mute);white-space:nowrap}
td.t{max-width:60ch} .s{display:block;font-size:12px;color:var(--mute)}
.bad{color:#b3412f} .ok{color:var(--acc)}
"""
)
_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"fLaC", ".flac"),
    (b"RIFF", ".wav"),
    (b"OggS", ".ogg"),
    (b"ID3", ".mp3"),
    (b"\xff\xfb", ".mp3"),
)


def audio_suffix(data: bytes) -> str:
    """File extension from the first bytes of the audio (``.wav`` by default)."""
    for magic, suffix in _MAGIC:
        if data.startswith(magic):
            return suffix
    return ".wav"


def prepared_status(prepared: str | Path) -> dict[str, str]:
    """id -> preparation outcome: split name if accepted, ``rejected: <reasons>`` if rejected."""
    from .dataset import read_jsonl

    root = Path(prepared)
    status: dict[str, str] = {}
    for path in sorted(root.glob("*.jsonl")):
        if path.name.endswith(".work.jsonl"):
            continue
        if path.name == "rejected.jsonl":
            for row in read_jsonl(path):
                reasons = row.get("reasons") or [row.get("error") or "error"]
                status[str(row["id"])] = "rejected: " + ", ".join(map(str, reasons))
        else:
            for row in read_jsonl(path):
                status.setdefault(str(row["id"]), path.stem)
    return status


def select(
    rows: Iterable[dict[str, Any]],
    limit: int,
    *,
    sample: bool = False,
    seed: int = 0,
    grep: str = "",
    only: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Pick up to ``limit`` rows: the first or random ones (reservoir), with filters."""
    needle = grep.lower()
    chosen: list[dict[str, Any]] = []
    rng = random.Random(seed)
    seen = 0
    for row in rows:
        if only is not None and str(row["id"]) not in only:
            continue
        text = f"{row.get('text') or ''} {row.get('text_stressed') or ''}".lower()
        if needle and needle not in text:
            continue
        if not sample:
            chosen.append(row)
            if len(chosen) >= limit:
                break
            continue
        seen += 1
        if len(chosen) < limit:
            chosen.append(row)
        else:
            slot = rng.randrange(seen)
            if slot < limit:
                chosen[slot] = row
    return chosen


def _duration(audio: bytes | str) -> float | None:
    try:
        import io

        import soundfile as sf

        info = sf.info(io.BytesIO(audio) if isinstance(audio, bytes) else audio)
        return float(info.frames) / float(info.samplerate)
    except Exception:  # duration is informational: unreadable audio does not break the page
        return None


def write_page(
    rows: Sequence[dict[str, Any]],
    out: str | Path,
    *,
    title: str,
    status: dict[str, str] | None = None,
) -> Path:
    """Write ``out/index.html`` and ``out/audio/*``; return the page path."""
    root = Path(out)
    audio_dir = root / "audio"
    if audio_dir.exists():
        shutil.rmtree(audio_dir)
    audio_dir.mkdir(parents=True)
    body: list[str] = []
    for number, row in enumerate(rows, 1):
        audio = row["audio"]
        if isinstance(audio, bytes):
            name = f"{number:04d}{audio_suffix(audio)}"
            (audio_dir / name).write_bytes(audio)
        else:
            name = f"{number:04d}{Path(audio).suffix or '.wav'}"
            shutil.copyfile(audio, audio_dir / name)
        seconds = _duration(audio)
        state = (status or {}).get(str(row["id"]), "")
        state_html = (
            f'<span class="s {"bad" if state.startswith("rejected") else "ok"}">'
            f"{html.escape(state)}</span>"
            if status is not None
            else ""
        )
        marked = str(row.get("text_stressed") or "")
        body.append(
            "<tr>"
            f'<td class="n">{number}<span class="s">{html.escape(str(row["id"]))}</span></td>'
            f'<td class="n">{html.escape(str(row.get("speaker") or ""))}'
            f'<span class="s">{"" if seconds is None else f"{seconds:.2f} s"}</span></td>'
            f'<td><audio controls preload="none" src="audio/{name}"></audio>{state_html}</td>'
            f'<td class="t">{html.escape(str(row.get("text") or ""))}'
            + (f'<span class="s">{html.escape(marked)}</span>' if marked else "")
            + "</td></tr>"
        )
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{PAGE_STYLE}</style></head><body>"
        f"<h1>{html.escape(title)}</h1><p>rows: {len(rows)}</p>"
        '<div class="wrap"><table><tr><th>#</th><th>speaker</th><th>audio</th>'
        "<th>text / stress-marked</th></tr>"
        + "".join(body)
        + f"</table></div><script>{SCRIPT}</script></body></html>\n"
    )
    target = root / "index.html"
    target.write_text(page, encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vocula.data.listen", description="Listen to dataset clips"
    )
    parser.add_argument("dataset", nargs="?", default=None, help="directory or Hub id")
    parser.add_argument("--config", type=Path, default=None, help="take the dataset from a config")
    parser.add_argument("--raw-dir", default=None, help="where the Hub dataset is downloaded")
    parser.add_argument("--split", default="train", help="split: train or config:split")
    parser.add_argument("--voices", nargs="+", default=None, help="only these speakers")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument(
        "--sample", action="store_true", help="random rows instead of the first ones"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grep", default="", help="text substring")
    parser.add_argument("--prepared", type=Path, default=None, help="prepared dataset")
    parser.add_argument("--rejected", action="store_true", help="only rejected rows")
    parser.add_argument("--out", type=Path, required=True, help="page directory")
    args = parser.parse_args(argv)
    if (args.dataset is None) == (args.config is None):
        parser.error("exactly one of DATASET and --config is required")
    if args.rejected and args.prepared is None:
        parser.error("--rejected requires --prepared")

    if args.config is not None:
        from ..config import load_config
        from .source import split_ref

        data = load_config(args.config).data
        source = open_config(data)
        split = str(split_ref(data, args.split))
        name = data.dataset
    else:
        source = open_dataset(args.dataset, raw_dir=args.raw_dir)
        split, name = args.split, str(args.dataset)
    status = prepared_status(args.prepared) if args.prepared is not None else None
    only = None
    if args.rejected and status is not None:
        only = {key for key, value in status.items() if value.startswith("rejected")}
    rows = select(
        source.rows(split, args.voices),
        args.limit,
        sample=args.sample,
        seed=args.seed,
        grep=args.grep,
        only=only,
    )
    page = write_page(rows, args.out, title=f"{name} — {split}", status=status)
    print(json.dumps({"page": str(page), "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
