"""``vocula-homograph``: train a small model that reads homographs in context."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _teacher(code: str, spec: str | None, device: str) -> Any:
    if spec:
        module, _, name = spec.partition(":")
        folder = Path.cwd()
        if module.endswith(".py"):
            folder, module = Path(module).resolve().parent, Path(module).stem
        sys.path.insert(0, str(folder))  # by name: worker processes import it the same way
        return getattr(importlib.import_module(module), name or "factory")(device)
    from ..frontend import languages

    factory = languages.get(code).homograph_teacher
    if factory is None:
        raise SystemExit(f"language {code!r} has no homograph teacher: use --teacher or --marked")
    teacher = factory(device)
    if teacher is None:
        raise SystemExit(f"the homograph teacher of {code!r} is unavailable (see the warning)")
    return teacher


def _model_options(pairs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--model expects key=value, got {pair!r}")
        out[key] = json.loads(value)
    return out


def _require_onnx() -> None:
    """Both export modes need the package ``onnx``: say so before hours of training."""
    try:
        importlib.import_module("onnx")
    except ImportError as err:
        raise SystemExit(
            "export needs the package onnx: pip install onnx, or train with --no-export"
        ) from err


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vocula-homograph", description=__doc__.splitlines()[0] if __doc__ else None
    )
    commands = parser.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="texts → phrases with homographs (jsonl)")
    collect.add_argument("language")
    collect.add_argument("texts", nargs="+", type=Path, help="parquet, jsonl or text files")
    collect.add_argument("--out", type=Path, required=True)
    collect.add_argument("--column", default="text", help="text column of parquet and jsonl")
    collect.add_argument("--marked", action="store_true", help="text with stress marks: labels")
    collect.add_argument("--per-word", type=int, default=3000, help="phrases per homograph")
    collect.add_argument("--limit", type=int, default=0, help="stop after this many phrases")
    collect.add_argument("--workers", type=int, default=8)
    collect.add_argument("--exclude", type=Path, nargs="*", default=[], help="eval sentences")

    label = commands.add_parser("label", help="phrases → teacher probabilities")
    label.add_argument("language")
    label.add_argument("phrases", type=Path)
    label.add_argument("--out", type=Path, required=True)
    label.add_argument("--device", default="cpu")
    label.add_argument("--teacher", metavar="FILE.py:FACTORY",
                       help="your own teacher: a function of the device in a file or a module "
                       "(default: the teacher of the language)")  # fmt: skip
    label.add_argument("--relabel", action="store_true", help="also homographs with labels")

    train = commands.add_parser("train", help="labeled phrases → model")
    train.add_argument("language")
    train.add_argument("data", nargs="+", type=Path)
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--device", default="cuda")
    train.add_argument("--steps", type=int, default=60000)
    train.add_argument("--batch", type=int, default=512)
    train.add_argument("--lr", type=float, default=1e-3)
    train.add_argument("--known-weight", type=float, default=0.3)
    train.add_argument("--holdout", type=int, default=20000)
    train.add_argument("--eval-every", type=int, default=5000)
    train.add_argument("--workers", type=int, default=8)
    train.add_argument("--evaluate", type=Path, nargs="*", default=[],
                       help="stress-marked sentences: accuracy on their homographs")  # fmt: skip
    train.add_argument("--model", nargs="*", default=[], metavar="KEY=VALUE",
                       help="model size: dim=256 layers=6 heads=4 ff=1024")  # fmt: skip
    train.add_argument("--init", type=Path, help="continue from this trained model's directory")
    train.add_argument("--no-export", action="store_true")

    export = commands.add_parser("export", help="model → ONNX (fp32 and int8)")
    export.add_argument("model", type=Path)
    export.add_argument("--no-int8", action="store_true")

    args = parser.parse_args(argv)
    from . import data

    if args.command == "collect":
        exclude = [line for path in args.exclude for line in data.read_texts([path])]
        data.collect(
            args.language, data.read_texts(args.texts, args.column), args.out,
            marked=args.marked, per_word=args.per_word, limit=args.limit, workers=args.workers,
            exclude=[data.unmark(text)[0] for text in exclude],
        )  # fmt: skip
    elif args.command == "label":
        teacher = _teacher(args.language, args.teacher, args.device)
        data.label(teacher, args.phrases, args.out, relabel=args.relabel)
    elif args.command == "train":
        from .train import TrainConfig, export_model, marked_accuracy, train_model

        if not args.no_export:
            _require_onnx()
        evaluate = None
        if args.evaluate:
            readings = data.language(args.language).stress_readings
            rows = []
            for text in data.read_texts(args.evaluate):
                plain, marks = data.unmark(text)
                row = data.analyse(plain, readings, marks)
                if row is not None:
                    rows.append(row)
            print(f"evaluation: {len(rows)} sentences")
            evaluate = marked_accuracy(rows)
        cfg = TrainConfig(
            language=args.language, steps=args.steps, batch=args.batch, lr=args.lr,
            known_weight=args.known_weight, holdout=args.holdout, eval_every=args.eval_every,
            workers=args.workers, device=args.device, model=_model_options(args.model),
        )  # fmt: skip
        best = train_model(cfg, args.data, args.run, evaluate=evaluate, init=args.init)
        if not args.no_export:
            for path in export_model(best):
                print(path)
    else:
        from .train import export_model

        _require_onnx()
        for path in export_model(args.model, int8=not args.no_int8):
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
