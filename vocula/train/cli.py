"""Training command line: ``vocula-train``."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

import torch

from .. import checkpoint
from ..config import Config, load_config
from ..hub import resolve_source
from .schedule import trunk_steps
from .trainer import DEADLINE_MARGIN_S, Trainer, find_last

# Exit code if the ``--deadline`` passed before the start (a launcher can read it as "stopped").
DEADLINE_PASSED_EXIT = 3


def parse_deadline(value: str, now: float | None = None) -> float:
    """``--deadline``: hours from ``now`` (``"7.5"``) or an ISO 8601 moment → Unix time."""
    current = time.time() if now is None else now
    try:
        hours = float(value)
    except ValueError:
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError as err:
            raise ValueError(f"--deadline: neither hours nor an ISO moment: {value!r}") from err
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("--deadline: the number of hours must be positive")
    return current + hours * 3600.0


def parse_trace(value: str | None) -> tuple[int, int] | None:
    """``--profile-trace A:B`` → ``(A, B)``: steps ``A..B-1`` (zero-based), ``0 <= A < B``."""
    if not value:
        return None
    first, sep, last = value.partition(":")
    try:
        start, stop = int(first), int(last)
    except ValueError as err:
        raise ValueError(f"--profile-trace: expected A:B, not {value!r}") from err
    if not sep or not 0 <= start < stop:
        raise ValueError("--profile-trace: expected A:B with 0 <= A < B")
    return start, stop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vocula-train", description="Vocula training")
    parser.add_argument(
        "--config", help="YAML/JSON; with --resume defaults to <output>/config.json"
    )
    parser.add_argument("overrides", nargs="*", help="config overrides: section.key=value")
    parser.add_argument("--output", required=True, help="run directory, e.g. runs/base")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from <output>/ckpt/last (start from scratch if there is no checkpoint yet)",
    )
    parser.add_argument(
        "--branch-from",
        metavar="CKPT",
        help="trunk checkpoint: run the cooldown for the --steps budget (a WSD branch)",
    )
    parser.add_argument("--device", default=None, help="defaults to cuda if available")
    parser.add_argument("--steps", type=int, default=None, help="step budget (train.steps)")
    parser.add_argument(
        "--branch-budgets",
        default="",
        metavar="N,N",
        help="budgets of future branches: their branching steps are added to train.keep_steps",
    )
    parser.add_argument(
        "--until",
        type=int,
        default=None,
        metavar="N",
        help="stop at step N (saving last); continue later with --resume",
    )
    parser.add_argument(
        "--profile",
        type=int,
        default=0,
        metavar="N",
        help="instead of training, time N steps by parts and print JSON (step profile)",
    )
    parser.add_argument(
        "--profile-trace",
        metavar="A:B",
        default=None,
        help="torch.profiler trace of steps A..B-1 to <output>/profile.txt and profile.json",
    )
    parser.add_argument(
        "--init-from",
        metavar="CKPT",
        help="fine-tuning: weights (and judges after gan_start) from a checkpoint (a directory or "
        "a Hugging Face repository), step 0, own schedule",
    )
    parser.add_argument(
        "--deadline",
        metavar="HOURS|ISO",
        help="after this deadline (minus --deadline-margin) save last and exit",
    )
    parser.add_argument(
        "--deadline-margin",
        type=float,
        default=DEADLINE_MARGIN_S,
        metavar="S",
        help="seconds before --deadline reserved for saving (default %(default)s)",
    )
    parser.add_argument(
        "--stop-file",
        metavar="PATH",
        help="if this file appears, save last after the current step and exit",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> Config:
    """Run config from arguments: file, overrides, ``--steps``, ``--branch-budgets``."""
    source = args.config
    if source is None and args.resume:
        source = str(Path(args.output) / checkpoint.CONFIG)
    if source is None:
        raise SystemExit(
            "vocula-train: --config is required (or --resume with an existing run directory)"
        )
    overrides = list(args.overrides)
    if args.steps is not None:
        overrides.append(f"train.steps={args.steps}")
    cfg = load_config(source, overrides)
    if args.branch_budgets:
        budgets = [int(item) for item in args.branch_budgets.split(",") if item.strip()]
        keep = sorted({*cfg.train.keep_steps, *trunk_steps(budgets, cfg.train)})
        cfg = cfg.replace(train={"keep_steps": keep})
    return cfg


def main(argv: Sequence[str] | None = None, trainer: Callable[..., Trainer] = Trainer) -> None:
    """``trainer`` builds the trainer: ``Trainer`` or a subclass of your own."""
    args = build_parser().parse_intermixed_args(argv)
    if args.resume and args.branch_from:
        raise SystemExit("vocula-train: --resume and --branch-from are mutually exclusive")
    cfg = resolve_config(args)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    resume = args.resume
    if resume:
        try:
            find_last(args.output)
        except FileNotFoundError:
            print("vocula-train: no checkpoint yet, starting from scratch", file=sys.stderr)
            resume = False
    if args.init_from and args.branch_from:
        raise SystemExit("vocula-train: --init-from and --branch-from are mutually exclusive")
    try:
        deadline = parse_deadline(args.deadline) if args.deadline else None
        trace = parse_trace(args.profile_trace)
    except ValueError as err:
        raise SystemExit(f"vocula-train: {err}") from err
    if deadline is not None and time.time() >= deadline - args.deadline_margin:
        # Before building the trainer (preload, run.json): a launcher can read code 3 as "stopped".
        print(
            "vocula-train: the --deadline has already passed, training not started", file=sys.stderr
        )
        raise SystemExit(DEADLINE_PASSED_EXIT)
    run = trainer(
        cfg,
        args.output,
        device=device,
        resume=resume,
        branch_from=args.branch_from,
        init_from=None if resume or not args.init_from else resolve_source(args.init_from),
    )
    try:
        if args.profile > 0:
            print(json.dumps(run.profile(args.profile), ensure_ascii=False, indent=2))
        else:
            result = run.train(
                args.until,
                deadline=deadline,
                stop_file=args.stop_file,
                deadline_margin=args.deadline_margin,
                profile_trace=trace,
            )
            print(result)
    finally:
        run.close()


if __name__ == "__main__":
    main()
