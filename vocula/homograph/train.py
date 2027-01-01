"""Training a homograph model on labeled phrases (``data``)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .data import (
    PhraseLines,
    Row,
    encode_group_arrays,
    groups_of,
    readings_at,
    vowel_test,
)
from .model import StressNet, TorchReader, parameters
from .runtime import Alphabet, ModelConfig, alphabet_for

CHARS = 128  # characters per phrase of a full batch, padding included
Evaluate = Callable[[TorchReader], dict[str, float]]


@dataclass
class TrainConfig:
    language: str
    steps: int = 60000
    batch: int = 512
    lr: float = 1e-3
    warmup: int = 1000
    known_weight: float = 0.3
    holdout: int = 20000
    eval_every: int = 5000
    workers: int = 8
    seed: int = 0
    device: str = "cuda"
    model: dict[str, Any] = field(default_factory=dict)  # ModelConfig fields: dim, layers, ...


class Phrases(Dataset):
    """Training examples of ``rows``; ``order`` — the indices to use."""

    def __init__(
        self, rows: Sequence[Row], order: np.ndarray, alphabet: Alphabet,
        vowels: Callable[[str], bool],
    ):  # fmt: skip
        self.rows = rows
        self.order = order
        self.alphabet = alphabet
        self.vowels = vowels

    def __len__(self) -> int:
        return len(self.order)

    def __getitem__(self, index: int) -> tuple[np.ndarray, ...]:
        row = self.rows[int(self.order[index])]
        ids, upper = self.alphabet.encode(row["text"])
        return (ids, upper, *encode_group_arrays(groups_of(row, self.vowels)))


class ByLength(Sampler[list[int]]):
    """Random batches of phrases of similar length: at most ``batch`` phrases and ``chars``
    characters with padding, so a batch of long phrases does not take several times the memory.
    Lengths are matched within random pools of ``POOL`` batches; the order is new every epoch."""

    POOL = 50

    def __init__(self, lengths: np.ndarray, batch: int, chars: int, seed: int = 0) -> None:
        self.lengths = lengths
        self.batch = batch
        self.chars = chars
        self.rng = np.random.default_rng(seed)

    def __iter__(self) -> Iterator[list[int]]:
        order = self.rng.permutation(len(self.lengths))
        size = self.batch * self.POOL
        for start in range(0, len(order), size):
            pool = order[start : start + size]
            pool = pool[np.argsort(self.lengths[pool], kind="stable")[::-1]]
            batches, at = [], 0
            while at < len(pool):  # the first phrase is the longest
                count = min(self.batch, max(1, self.chars // int(self.lengths[pool[at]])))
                batches.append(pool[at : at + count].tolist())
                at += count
            for i in self.rng.permutation(len(batches)):
                yield batches[i]


def collate(items: list[tuple[np.ndarray, ...]]) -> dict[str, torch.Tensor]:
    width = max(len(item[0]) for item in items)
    ids = torch.zeros(len(items), width, dtype=torch.long)
    upper = torch.zeros_like(ids)
    mask = torch.zeros(len(items), width, dtype=torch.bool)
    rows, pos, target, kind = [], [], [], []
    for b, (a, u, p, t, k) in enumerate(items):
        ids[b, : len(a)] = torch.from_numpy(a)
        upper[b, : len(u)] = torch.from_numpy(u)
        mask[b, : len(a)] = True
        rows.append(torch.full((len(p),), b, dtype=torch.long))
        pos.append(torch.from_numpy(p))
        target.append(torch.from_numpy(t))
        kind.append(torch.from_numpy(k))
    return {
        "ids": ids, "upper": upper, "mask": mask, "row": torch.cat(rows), "pos": torch.cat(pos),
        "target": torch.cat(target), "kind": torch.cat(kind),
    }  # fmt: skip


def _picked(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    pos = batch["pos"]
    picked = logits[batch["row"].unsqueeze(1), pos.clamp(min=0)].float()
    return picked.masked_fill(pos < 0, float("-inf"))


def group_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Soft cross-entropy per group, averaged over homographs and over known words, and the
    share of groups whose top candidate is the target's."""
    picked = _picked(logits, batch)
    logp = torch.log_softmax(picked, dim=-1).masked_fill(batch["pos"] < 0, 0.0)
    loss = -(batch["target"] * logp).sum(-1)
    right = (picked.argmax(-1) == batch["target"].argmax(-1)).float()
    hom = batch["kind"] > 0.5
    zero = loss.sum() * 0

    def mean(values: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
        return values[where].mean() if bool(where.any()) else zero

    return {
        "hom": mean(loss, hom),
        "known": mean(loss, ~hom),
        "hom_acc": mean(right, hom),
        "known_acc": mean(right, ~hom),
    }


def cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))


def _to(batch: dict[str, torch.Tensor], device: str) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _autocast(device: str) -> Any:
    kind = device.split(":")[0]
    if kind == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type=kind, enabled=False)


@torch.inference_mode()
def agreement(model: StressNet, loader: DataLoader, device: str) -> dict[str, float]:
    """Share of held-out groups where the model's top candidate is the label's."""
    was_training = model.training
    model.eval()
    counts = np.zeros(4)
    for batch in loader:
        batch = _to(batch, device)
        with _autocast(device):
            logits = model(batch["ids"], batch["upper"], batch["mask"])
        right = (_picked(logits, batch).argmax(-1) == batch["target"].argmax(-1)).float()
        hom = batch["kind"] > 0.5
        counts += [
            float(hom.sum()),
            float(right[hom].sum()),
            float((~hom).sum()),
            float(right[~hom].sum()),
        ]
    model.train(was_training)
    return {"agreement": counts[1] / max(1, counts[0]), "known": counts[3] / max(1, counts[2])}


def marked_accuracy(rows: Sequence[Row]) -> Evaluate:
    """``evaluate`` over phrases with one-hot targets (stress-marked sentences, ``collect
    --marked``): the share of homographs whose most probable reading is the marked one."""

    def evaluate(reader: TorchReader) -> dict[str, float]:
        right = total = 0
        for row in rows:
            for start, end, positions, probs in row["homographs"]:
                if probs is None:
                    continue
                text = row["text"]
                readings = readings_at(text, start, end, positions)
                found = reader.probabilities(text, [(start, end, readings)])
                if (start, end) in found:
                    total += 1
                    right += int(np.argmax(found[(start, end)]) == int(np.argmax(probs)))
        return {"marked": right / max(1, total)}

    return evaluate


def train_model(
    cfg: TrainConfig,
    data: Sequence[str | Path],
    run: str | Path,
    *,
    evaluate: Evaluate | None = None,
    init: str | Path | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """Train on labeled phrase files ``data``; returns the directory of the best model. ``init`` —
    the directory of a trained model (``StressNet.save``) to continue from: its size and alphabet
    are kept, ``cfg.model`` may change only what holds no weights (``dropout``)."""
    torch.manual_seed(cfg.seed)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    rows = PhraseLines(data)
    if not len(rows):
        raise ValueError(f"no labeled phrases in {', '.join(map(str, data))}")
    order = np.random.default_rng(cfg.seed).permutation(len(rows))
    size = min(cfg.holdout, len(rows) // 10)  # small data: a tenth, the rest is for training
    if size < cfg.holdout:
        log(f"held out {size} phrases instead of {cfg.holdout}: the data has only {len(rows)}")
    held, order = order[:size], order[size:]
    held = held[np.argsort(rows.lengths[held], kind="stable")]  # less padding
    log(f"phrases: {len(order)} for training, {len(held)} held out")
    if init is None:
        model_cfg = ModelConfig(alphabet=alphabet_for(cfg.language), languages=(cfg.language,))
    else:
        model_cfg = ModelConfig.load(init)
    for key, value in cfg.model.items():
        setattr(model_cfg, key, value)
    alphabet, vowels = Alphabet(model_cfg.alphabet), vowel_test(cfg.language)
    loader = DataLoader(
        Phrases(rows, order, alphabet, vowels),
        batch_sampler=ByLength(rows.lengths[order], cfg.batch, cfg.batch * CHARS, cfg.seed),
        num_workers=cfg.workers, collate_fn=collate, persistent_workers=cfg.workers > 0,
        pin_memory=cfg.device.startswith("cuda"),
    )  # fmt: skip
    held_loader = DataLoader(
        Phrases(rows, held, alphabet, vowels), batch_size=cfg.batch, num_workers=cfg.workers,
        collate_fn=collate,
    )  # fmt: skip
    model = StressNet(model_cfg)
    if init is not None:
        model.load_state_dict(StressNet.load(init).state_dict())
        log(f"continuing from {init}")
    model.to(cfg.device)
    log(f"parameters: {parameters(model) / 1e6:.2f}M")
    decayed = [p for n, p in model.named_parameters() if p.ndim >= 2 and "embedding" not in n]
    other = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "embedding" not in n)]
    optimizer = torch.optim.AdamW(
        [{"params": decayed, "weight_decay": 0.01}, {"params": other, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.98),
    )  # fmt: skip
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: cosine(s, cfg.steps, cfg.warmup)
    )
    (run / "train.json").write_text(json.dumps(cfg.__dict__, indent=1), encoding="utf-8")
    history = (run / "log.jsonl").open("a", encoding="utf-8")
    step, started, best = 0, time.time(), -1.0
    model.train()
    while step < cfg.steps:
        for batch in loader:
            batch = _to(batch, cfg.device)
            with _autocast(cfg.device):
                logits = model(batch["ids"], batch["upper"], batch["mask"])
            parts = group_loss(logits, batch)
            loss = parts["hom"] + cfg.known_weight * parts["known"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 100 == 0:
                log(
                    f"step {step}: homographs {float(parts['hom']):.3f} "
                    f"({float(parts['hom_acc']):.3f}) known {float(parts['known']):.3f} "
                    f"({float(parts['known_acc']):.3f}) lr {schedule.get_last_lr()[0]:.2e} "
                    f"{step / (time.time() - started):.1f} steps/s"
                )
            if step % cfg.eval_every == 0 or step >= cfg.steps:
                record: dict[str, Any] = {"step": step, **agreement(model, held_loader, cfg.device)}
                if evaluate is not None:
                    record.update(evaluate(TorchReader(model, cfg.device)))
                model.train()
                log(json.dumps(record, ensure_ascii=False))
                history.write(json.dumps(record, ensure_ascii=False) + "\n")
                history.flush()
                model.save(run / "last")
                score = sum(v for k, v in record.items() if k not in ("step", "known"))
                if score > best:
                    best = score
                    model.save(run / "best")
            if step >= cfg.steps:
                break
    history.close()
    return run / "best"


_GRAPH_NAMES = ("ids", "upper", "mask", "logits")


def export_model(directory: str | Path, *, int8: bool = True) -> list[Path]:
    """Export a trained model (``StressNet.save``) to ONNX next to its weights: ``model.onnx``
    and, with ``int8``, the dynamically quantized ``model.int8.onnx`` (as accurate, ~4 times
    smaller and faster on the CPU)."""
    from .runtime import GRAPH_FILE, INT8_GRAPH_FILE

    directory = Path(directory)
    model = StressNet.load(directory)
    ids = torch.zeros(2, 16, dtype=torch.long)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 10:] = False
    graph = directory / GRAPH_FILE
    torch.onnx.export(
        model, (ids, torch.zeros_like(ids), mask), str(graph), opset_version=17,
        input_names=["ids", "upper", "mask"], output_names=["logits"], dynamo=False,
        dynamic_axes={name: {0: "batch", 1: "length"} for name in _GRAPH_NAMES},
    )  # fmt: skip
    out = [graph]
    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(graph), str(directory / INT8_GRAPH_FILE), weight_type=QuantType.QInt8)
        out.append(directory / INT8_GRAPH_FILE)
    return out
