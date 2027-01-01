"""HTML page for listening to validation samples across training steps."""

from __future__ import annotations

import argparse
import html
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

SAMPLES = "samples"
REFERENCE = "reference"
INDEX = "index.json"
VARIANTS: tuple[str, ...] = ("ema", "raw", "ema-plain", "raw-plain")

STYLE = """
:root{--bg:#fafaf8;--fg:#1d1d1b;--mute:#6b6b66;--line:#e4e3de;--ref:#eef1f7;--cool:#e8f3e6;
  --acc:#2f5d50}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mute:#9a9992;
  --line:#2c2c2a;--ref:#1d2230;--cool:#1e2e22;--acc:#8fc3b2}}
body{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);
  font:14px/1.45 system-ui,-apple-system,sans-serif}
h1{font-size:20px;margin:0 0 4px} p{margin:0 0 16px;color:var(--mute);max-width:75ch}
.tabs{display:flex;gap:8px;margin:16px 0;flex-wrap:wrap}
.tab{border:1px solid var(--line);background:none;color:var(--fg);padding:6px 12px;
  border-radius:6px;cursor:pointer;font:inherit}
.tab.on{border-color:var(--acc);color:var(--acc);font-weight:600}
.wrap{overflow-x:auto} table{border-collapse:collapse;min-width:100%}
th,td{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--bg);font-weight:500;font-size:12px;
  color:var(--mute);max-width:260px;vertical-align:bottom}
td.step{font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}
tr.ref{background:var(--ref)} tr.cool td.step{color:var(--acc)}
.v{display:block;font-size:11px;color:var(--mute)}
section{display:none} section.on{display:block}
audio{height:30px;width:200px}
"""

SCRIPT = """
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on',t===b));
  document.querySelectorAll('section').forEach(s=>s.classList.toggle('on',s.id===b.dataset.tab));
});
document.addEventListener('play',e=>{
  document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()});
},true);
"""


def read_run(run: str | Path) -> dict[str, Any]:
    """Run steps: ``{"run", "steps": [{"step", "cooled", "phrases": [...]}], "reference"}``.

    WAV paths in phrases are relative to ``<run>/samples``; ``reference`` maps slot number → path.
    Unreadable ``index.json`` files are skipped.
    """
    root = Path(run) / SAMPLES
    steps: list[dict[str, Any]] = []
    for path in sorted(root.glob(f"step-*/{INDEX}")):
        try:
            index = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        steps.append(
            {
                "step": int(index.get("step", 0)),
                "cooled": bool(index.get("cooled", False)),
                "phrases": list(index.get("phrases", [])),
            }
        )
    steps.sort(key=lambda item: item["step"])
    reference = {
        int(path.stem): f"{REFERENCE}/{path.name}"
        for path in sorted((root / REFERENCE).glob("*.wav"))
        if path.stem.isdigit()
    }
    return {"run": str(run), "steps": steps, "reference": reference}


def phrases(run: dict[str, Any]) -> list[dict[str, Any]]:
    """Run phrases by slot (text and id from the last step that has the slot)."""
    known: dict[int, dict[str, Any]] = {}
    for step in run["steps"]:
        for phrase in step["phrases"]:
            known[int(phrase["slot"])] = phrase
    return [known[slot] for slot in sorted(known)]


def _audio(src: str, label: str) -> str:
    return (
        f'<span class="v">{html.escape(label)}</span>'
        f'<audio controls preload="none" src="{html.escape(src)}"></audio>'
    )


def _link(base: Path, run: str, relative: str) -> str:
    target = Path(run) / SAMPLES / relative
    return Path(os.path.relpath(target.resolve(), base.resolve())).as_posix()


def _cell(base: Path, run: str, phrase: dict[str, Any] | None) -> str:
    if phrase is None:
        return "<td></td>"
    files = phrase.get("files", {})
    items = [_audio(_link(base, run, files[v]), v) for v in VARIANTS if v in files]
    items += [
        _audio(_link(base, run, path), name)
        for name, path in sorted(files.items())
        if name not in VARIANTS
    ]
    return "<td>" + "".join(items) + "</td>"


def run_section(base: Path, label: str, run: dict[str, Any], tab: str) -> str:
    """Run tab: rows are steps, columns are phrases."""
    slots = phrases(run)
    head = "".join(
        f"<th>{int(p['slot']):02d} · {html.escape(str(p.get('group', '')))}<br>"
        f"{html.escape(str(p.get('text', '')))}</th>"
        for p in slots
    )
    rows = []
    if run["reference"]:
        cells = "".join(
            "<td>"
            + (
                _audio(_link(base, run["run"], run["reference"][int(p["slot"])]), "recording")
                if int(p["slot"]) in run["reference"]
                else ""
            )
            + "</td>"
            for p in slots
        )
        rows.append(f'<tr class="ref"><td class="step">recording</td>{cells}</tr>')
    for step in run["steps"]:
        by_slot = {int(p["slot"]): p for p in step["phrases"]}
        cells = "".join(_cell(base, run["run"], by_slot.get(int(p["slot"]))) for p in slots)
        kind = ' class="cool"' if step["cooled"] else ""
        mark = " ❄" if step["cooled"] else ""
        rows.append(f'<tr{kind}><td class="step">{step["step"]}{mark}</td>{cells}</tr>')
    return (
        f'<section id="{tab}"><div class="wrap"><table><tr><th>{html.escape(label)}</th>'
        f"{head}</tr>{''.join(rows)}</table></div></section>"
    )


def phrase_section(
    base: Path, phrase_id: str, text: str, runs: Sequence[tuple[str, dict[str, Any]]], tab: str
) -> str:
    """Phrase tab: rows are steps, columns are runs (phrase matched by ``id``)."""
    steps = sorted({step["step"] for _, run in runs for step in run["steps"]})
    head = "".join(f"<th>{html.escape(label)}</th>" for label, _ in runs)
    rows = []
    for number in steps:
        cells = []
        for _, run in runs:
            found = None
            for step in run["steps"]:
                if step["step"] == number:
                    found = next(
                        (p for p in step["phrases"] if str(p.get("id")) == phrase_id), None
                    )
            cells.append(_cell(base, run["run"], found))
        rows.append(f'<tr><td class="step">{number}</td>{"".join(cells)}</tr>')
    return (
        f'<section id="{tab}"><p>{html.escape(text)}</p><div class="wrap"><table>'
        f"<tr><th>step</th>{head}</tr>{''.join(rows)}</table></div></section>"
    )


def page(runs: Sequence[tuple[str, str | Path]], out: str | Path, title: str = "") -> str:
    """Page HTML for runs ``(label, directory)``; links are relative to ``out``."""
    base = Path(out).resolve().parent
    loaded = [(label, read_run(path)) for label, path in runs]
    tabs: list[str] = []
    sections: list[str] = []
    for number, (label, run) in enumerate(loaded):
        tab = f"run{number}"
        tabs.append(f'<button class="tab" data-tab="{tab}">{html.escape(label)}</button>')
        sections.append(run_section(base, label, run, tab))
    if len(loaded) > 1:
        seen: dict[str, str] = {}
        for _, run in loaded:
            for phrase in phrases(run):
                seen.setdefault(str(phrase.get("id")), str(phrase.get("text", "")))
        for number, (phrase_id, text) in enumerate(seen.items()):
            tab = f"phrase{number}"
            tabs.append(f'<button class="tab" data-tab="{tab}">phrase {number:02d}</button>')
            sections.append(phrase_section(base, phrase_id, text, loaded, tab))
    if tabs:
        tabs[0] = tabs[0].replace('class="tab"', 'class="tab on"', 1)
        sections[0] = sections[0].replace("<section ", '<section class="on" ', 1)
    heading = html.escape(title or "Vocula validation samples")
    empty = "" if any(run["steps"] for _, run in loaded) else "<p>No samples: train.samples=0?</p>"
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{heading}</title><style>{STYLE}</style></head><body><h1>{heading}</h1>"
        "<p>Rows are steps (❄: WSD cooldown), the speaker's recording comes first; variants: "
        'ema/raw are the weights, -plain is without "+" marks.</p>'
        f'{empty}<div class="tabs">{"".join(tabs)}</div>{"".join(sections)}'
        f"<script>{SCRIPT}</script></body></html>\n"
    )


def _label(spec: str) -> tuple[str, str]:
    if "=" in spec and not Path(spec).exists():
        label, path = spec.split("=", 1)
        return label, path
    return Path(spec).name or spec, spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vocula.eval.listen", description="listening page for training samples"
    )
    parser.add_argument("runs", nargs="+", help="run directories (label=directory is allowed)")
    parser.add_argument("--out", type=Path, default=Path("listen.html"), help="page file")
    parser.add_argument("--title", default="", help="page title")
    args = parser.parse_args(argv)
    runs = [_label(spec) for spec in args.runs]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page(runs, args.out, args.title), encoding="utf-8")
    steps = sum(len(read_run(path)["steps"]) for _, path in runs)
    print(f"page: {args.out} ({len(runs)} runs, {steps} steps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
