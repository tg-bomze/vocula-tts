"""``vocula-eval``: what the model says and how fast — stress, CER, RTF."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import AudioConfig, Config
from ..data.align import Recognizer
from ..frontend import stressed_text
from ..frontend.language import segment
from ..hub import resolve_source
from ..infer import Spoken, Synthesizer, join_waves, write_wav
from ..types import Utterance
from . import asr as asr_metrics
from . import metrics, stress

FloatArray = NDArray[np.float32]

FORMAT = 1
SETS: tuple[str, ...] = ("test", "homographs")
DATASET_SETS: tuple[str, ...] = ("test", "validation", "homographs")
STT = "stt"  # name of the transcription service in the reports
MIXED = "mix"  # language label of a phrase in several languages
PAUSE_SECONDS = 0.1  # between sentences of one line
MAX_EXAMPLES = 20


def na(reason: str) -> str:
    """Value of a metric that cannot be computed."""
    return f"n/a ({reason})"


# --------------------------------------------------------------------------------------------
# sets
# --------------------------------------------------------------------------------------------


@dataclass
class Item:
    """One phrase of a set."""

    id: str
    text: str  # what the model reads (marked phrases: the text with "+" removed)
    reference: str  # what must be heard, in words: the CER reference
    category: str = ""
    marked: str | None = None  # text with "+"
    target: str | None = None  # target reading of the homograph («в+ырезать»)
    lang: str = ""  # language code, ``MIXED`` or "" (unknown): a hint for the transcription
    language: str = "auto"  # what the model is told to read the phrase in


def phrase_language(
    text: str, languages: Sequence[str] | None = None, language: str = "auto"
) -> str:
    """Language of a phrase as the frontend reads it (``language`` — the model's own): a code
    or ``MIXED``."""
    found = {span.language for span in segment(stress.strip_marks(text), language, languages)}
    return found.pop() if len(found) == 1 else MIXED if found else ""


def _spoken(text: str, normalizer: str = "vocula", language: str = "") -> str:
    try:
        return stress.strip_marks(asr_metrics.spoken(text, normalizer, language))
    except ValueError:
        return text


def eval_voice(cfg: Config) -> str:
    """Default evaluation voice: the model's first speaker (also the default synthesis voice)."""
    return cfg.model.speakers[0]


def _marked_item(
    id: str,
    marked: str,
    category: str = "",
    target: str | None = None,
    lang: str = "",
    language: str = "auto",
) -> Item:
    plain = stress.strip_marks(marked)
    return Item(id, plain, plain, category, marked, target, lang, language)


def _dataset_items(cfg: Config, split: str, voice: str, limit: int | None) -> list[Item]:
    """Stress-marked texts of dataset split ``split`` for ``voice`` (no audio is read)."""
    from ..data.dataset import read_jsonl, row_language
    from ..data.source import open_config, split_ref

    path = Path(cfg.data.prepared_dir) / f"{split}.jsonl"
    targets: dict[str, str] = {}
    if split == "homographs":
        try:
            rows = open_config(cfg.data).rows(
                split_ref(cfg.data, split), columns=("homograph_target",), audio="skip"
            )
            targets = {
                str(r["id"]): r["homograph_target"] for r in rows if r.get("homograph_target")
            }
        except (FileNotFoundError, ImportError, KeyError):
            pass
    model = cfg.model

    def languages_of(row: Mapping[str, Any], text: str) -> tuple[str, str]:
        """Label of the phrase and the language the model reads it in."""
        language = row_language(model, row)
        return str(row.get("lang") or "") or phrase_language(
            text, model.languages, language
        ), language

    out: list[Item] = []
    if path.is_file():
        for row in read_jsonl(path):
            if row["speaker"] == voice and row.get("stressed"):
                key = str(row["id"])
                category = row.get("category") or ""
                found = languages_of(row, row["text"])
                out.append(_marked_item(key, row["text"], category, targets.get(key), *found))
    else:
        try:
            source = open_config(cfg.data)
            rows = source.rows(split_ref(cfg.data, split), [voice], audio="skip")
            for row in rows:
                marked = row.get("text_stressed") or ""
                if marked:
                    out.append(
                        _marked_item(
                            str(row["id"]), marked, row.get("category") or "",
                            row.get("homograph_target") or None, *languages_of(row, marked),
                        )
                    )  # fmt: skip
        except FileNotFoundError as err:
            raise FileNotFoundError(
                f"no split {split!r} in {cfg.data.prepared_dir} or in {cfg.data.dataset}"
            ) from err
    return out[:limit] if limit is not None else out


def load_texts(
    path: str | Path,
    limit: int | None = None,
    normalizer: str = "vocula",
    languages: Sequence[str] | None = None,
    language: str = "auto",
) -> list[Item]:
    """Phrases of a text file, one per line: ``phrase`` or ``phrase<TAB>phrase in words``.

    A line with "+" is read by its marks too; without the second cell the CER reference is the
    phrase expanded by ``normalizer`` (``eval.normalizer``). ``languages`` — the model's languages,
    ``language`` — its own language (``model.language``).
    """
    path = Path(path)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    out: list[Item] = []
    for number, line in enumerate(lines[:limit] if limit is not None else lines):
        key = f"{path.stem}-{number:03d}"
        text, _, words = (cell.strip() for cell in line.partition("\t"))
        lang = phrase_language(text, languages, language)
        if "+" in text:
            item = _marked_item(key, text, lang=lang, language=language)
            item.reference = stress.strip_marks(words) or item.reference
            out.append(item)
        else:
            reference = words or _spoken(text, normalizer, lang)
            out.append(Item(key, text, reference, lang=lang, language=language))
    return out


def load_set(
    name: str, cfg: Config, *, limit: int | None = None, voice: str | None = None
) -> list[Item]:
    """Read dataset split ``name``; ``FileNotFoundError`` — the dataset has none.

    Only the phrases of ``voice`` are taken (default ``eval_voice(cfg)``): a phrase of another
    speaker read in this voice would measure something else.
    """
    if name not in DATASET_SETS:
        raise ValueError(f"unknown set {name!r}; available: {DATASET_SETS}")
    return _dataset_items(cfg, name, voice if voice is not None else eval_voice(cfg), limit)


# --------------------------------------------------------------------------------------------
# tools and synthesis
# --------------------------------------------------------------------------------------------


@dataclass
class Tools:
    """Everything used for measuring: recognizers, or the reason they are missing."""

    audio: AudioConfig
    asrs: dict[str, Any] = field(default_factory=dict)  # name → ASR | "n/a (...)"
    recognizer: Recognizer | str = "n/a (not set)"
    normalizer: str = "vocula"  # normalizer of references and hypotheses: vocula | module
    details: list[dict[str, Any]] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    def status(self) -> dict[str, Any]:
        def state(tool: Any) -> str:
            return tool if isinstance(tool, str) else str(getattr(tool, "name", "ok"))

        out: dict[str, Any] = {
            "asr": {name: state(tool) for name, tool in self.asrs.items()},
            "recognizer": state(self.recognizer),
            "normalizer": self.normalizer,
        }
        if self.failures:
            out["failures"] = {"n": len(self.failures), "examples": self.failures[:MAX_EXAMPLES]}
        return out

    def guard(self, what: str, make: Callable[[], Any]) -> Any:
        """Compute a metric; any exception → "n/a (... failed: ...)" and a ``failures`` line."""
        try:
            return make()
        except Exception as err:  # noqa: BLE001 — one failed metric must not crash eval
            self.failures.append(f"{what}: {type(err).__name__}: {err}")
            return na(f"{what} failed: {type(err).__name__}: {err}")


@dataclass
class Take:
    """One phrase spoken by the model."""

    wave: FloatArray
    predicted: str | None = None  # text with the stresses the model chose


@dataclass
class Job:
    """A set phrase encoded for all modes."""

    item: Item
    gold: Utterance | None  # stress-marked reference
    utts: dict[str, list[Utterance]]  # mode → phrases


def make_jobs(
    synth: Any, items: Sequence[Item], *, none_mode: bool = True
) -> tuple[list[Job], list[dict[str, str]]]:
    """Encode the set's phrases; whatever the frontend rejects goes to the skipped list."""
    jobs: list[Job] = []
    skipped: list[dict[str, str]] = []
    for item in items:
        try:
            if item.marked is None:
                jobs.append(Job(item, None, {"plain": synth.sentences(item.text)}))
                continue
            told: dict[str, Any] = {} if item.language == "auto" else {"language": item.language}
            gold = synth.encode(item.marked, stressed=True, **told)
            plain = synth.encode(item.text, normalize=False, **told)
            utts = {"marked": [gold], "plain": [plain]}
            if none_mode:
                bare = synth.encode(item.text, stress_mode="none", normalize=False, **told)
                utts["plain_none"] = [bare]
            jobs.append(Job(item, gold, utts))
        except ValueError as err:
            skipped.append({"id": item.id, "error": f"{type(err).__name__}: {err}"})
    return jobs, skipped


def unknown_tokens(jobs: Sequence[Job]) -> dict[str, Any]:
    """Out-of-inventory phonemes in all modes: token and phrase counts, examples."""
    tokens = 0
    phrases: list[str] = []
    examples: list[dict[str, Any]] = []
    for job in jobs:
        found = [phone for utts in job.utts.values() for utt in utts for phone in utt.unknown]
        if found:
            tokens += len(found)
            phrases.append(job.item.id)
            if len(examples) < MAX_EXAMPLES:
                examples.append({"id": job.item.id, "unknown": sorted(set(found))})
    return {"unknown_tokens": tokens, "unknown_phrases": len(phrases), "unknown_examples": examples}


def speak(
    synth: Any,
    jobs: Sequence[Job],
    mode: str,
    *,
    seed: int = 0,
    batch_size: int = 8,
    speaker: str | int = 0,
) -> list[Take]:
    """The model (or the export) reads the set in mode ``mode`` with voice ``speaker``."""
    flat = [utt for job in jobs for utt in job.utts[mode]]
    spoken = iter(synth.synthesize(flat, seed=seed, batch_size=batch_size, speaker=speaker))
    gap = round(PAUSE_SECONDS * synth.sample_rate)
    takes: list[Take] = []
    for job in jobs:
        parts = [next(spoken) for _ in job.utts[mode]]
        predicted = None
        if job.gold is not None and mode != "marked":
            predicted = stress.predicted_text(parts[0].utt, parts[0].probs)
        takes.append(Take(join_waves([part.wave for part in parts], gap), predicted))
    return takes


class OnnxSynthesizer:
    """A ``vocula-export`` export behind the ``Synthesizer`` interface, for evaluation.

    Phrases are encoded by the same frontend; plan and render are ONNX graphs (``int8=True`` —
    quantized). Each phrase is rendered in one chunk with seed ``sentence_seed(seed, text)``, as in
    ``Synthesizer``, so fp32 matches torch and the int8 difference is pure quantization.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        int8: bool = False,
        threads: int = 0,
        check_frontend: bool = True,
    ) -> None:
        from ..export.runtime import OnnxTTS

        self.tts = OnnxTTS(path, int8=int8, threads=threads, check_frontend=check_frontend)
        self.path = str(path)
        self.int8 = int8
        self.name = "vocula_onnx_int8" if int8 else "vocula_onnx"
        self.sample_rate = int(self.tts.sample_rate)
        self.hop = int(self.tts.hop)

    def encode(self, text: str, **options: Any) -> Utterance:
        return self.tts.encode(text, **options)

    def sentences(self, text: str, **options: Any) -> list[Utterance]:
        return list(self.tts.sentences(text, **options))

    def speaker_index(self, speaker: str | int) -> int:
        return self.tts.speaker_index(speaker)

    def synthesize(
        self,
        utts: Sequence[Utterance],
        *,
        seed: int = 0,
        batch_size: int = 1,
        speaker: str | int = 0,
        **options: Any,
    ) -> list[Spoken]:
        from ..export.runtime import sentence_seed

        del batch_size  # the graphs process one phrase at a time
        out: list[Spoken] = []
        for utt in utts:
            plan = self.tts.plan(
                utt, seed=sentence_seed(seed, utt.text), speaker=speaker, **options
            )
            wave = np.clip(self.tts.render(plan, 0, plan.frames), -1.0, 1.0).astype(np.float32)
            out.append(
                Spoken(
                    wave=wave,
                    utt=utt,
                    dur=np.asarray(plan.dur[0, : len(utt)], dtype=np.int64),
                    f0_hz=np.asarray(plan.f0_hz, dtype=np.float32),
                    probs=np.asarray(plan.probs[: utt.n_words], dtype=np.float32),
                    controls=np.asarray(plan.controls, dtype=np.float32),
                    seed=int(plan.seed),
                )
            )
        return out


# --------------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------------


def measure_cer(
    tools: Tools, tag: Mapping[str, str], jobs: Sequence[Job], waves: Sequence[FloatArray]
) -> dict[str, Any]:
    """CER and WER per recognizer; the recognized texts go to ``tools.details``."""
    out: dict[str, Any] = {}
    categories = sorted({job.item.category for job in jobs})
    langs = sorted({job.item.lang for job in jobs})
    for name, system in tools.asrs.items():
        if isinstance(system, str):
            out[name] = system
            continue
        errors: list[str] = []
        hyps: list[str | None] = [None] * len(jobs)
        for lang in langs:
            asr = asr_metrics.for_language(system, lang)
            chosen = [i for i, job in enumerate(jobs) if job.item.lang == lang]
            part = asr_metrics.transcribe(
                asr, [waves[i] for i in chosen], tools.audio.sample_rate, errors=errors
            )
            for i, hyp in zip(chosen, part, strict=True):
                hyps[i] = hyp
        if errors:
            tools.failures += [f"{name}: {error}" for error in errors[:MAX_EXAMPLES]]
        if jobs and all(hyp is None for hyp in hyps):
            out[name] = na(f"{name} failed: {errors[0] if errors else 'no hypotheses'}")
            continue
        scored = asr_metrics.score(
            [job.item.reference for job in jobs],
            hyps,
            normalizer=tools.normalizer,
            languages=[job.item.lang for job in jobs],
        )
        cers, wers = scored.pop("cers"), scored.pop("wers")
        if errors:
            scored["errors"] = errors[:5]
        for key, values, attribute in (
            ("by_category", categories, "category"),
            ("by_lang", langs, "lang"),
        ):
            if len(values) > 1:
                scored[key] = {
                    value: asr_metrics.aggregate(
                        [
                            c
                            for c, job in zip(cers, jobs, strict=True)
                            if c is not None and getattr(job.item, attribute) == value
                        ]
                    )
                    for value in values
                }
        out[name] = scored
        for job, hyp, cer, wer in zip(jobs, hyps, cers, wers, strict=True):
            tools.details.append(
                {**tag, "id": job.item.id, "asr": name, "hyp": hyp, "cer": cer, "wer": wer}
            )
    if not tools.asrs:
        out["none"] = na("no transcription service")
    return out


def measure_mode(
    tools: Tools, tag: Mapping[str, str], jobs: Sequence[Job], takes: Sequence[Take]
) -> dict[str, Any]:
    """Metrics of one mode on one set: ``n``, ``seconds``, ``cer`` and, depending on the set,
    ``stress`` and ``homographs``."""
    rate = tools.audio.sample_rate
    waves = [take.wave for take in takes]
    mode = tag["mode"]
    out: dict[str, Any] = {"n": len(takes), "seconds": sum(len(w) for w in waves) / rate}
    out["cer"] = measure_cer(tools, tag, jobs, waves)

    golds = [job.gold for job in jobs]
    if golds and all(gold is not None for gold in golds):
        recognizer = tools.recognizer
        block: dict[str, Any] = {}
        if isinstance(recognizer, str):
            block["audio"] = recognizer
        else:
            pairs = [(gold, take.wave) for gold, take in zip(golds, takes, strict=True) if gold]
            block["audio"] = tools.guard(
                "stress from audio", lambda: stress.audio_accuracy(recognizer, pairs, rate)
            )
        if mode != "marked":
            block["text"] = stress.text_accuracy(
                (stressed_text(gold), take.predicted or "")
                for gold, take in zip(golds, takes, strict=True)
                if gold
            )
        out["stress"] = block

        targets = [
            (gold, take, job.item.target)
            for gold, take, job in zip(golds, takes, jobs, strict=True)
            if gold is not None and job.item.target
        ]
        if targets:
            block = {}
            if isinstance(recognizer, str):
                block["audio"] = recognizer
            else:
                items = [(gold, take.wave, target) for gold, take, target in targets]
                block["audio"] = tools.guard(
                    "homographs from audio",
                    lambda: metrics.homograph_audio(recognizer, items, rate),
                )
            if mode != "marked":
                block["text"] = metrics.homograph_text(
                    (stressed_text(gold), take.predicted or "", target)
                    for gold, take, target in targets
                )
            out["homographs"] = block
    return out


def _safe_name(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text)[:120]


def evaluate(
    engines: Mapping[str, Any],
    sets: Mapping[str, list[Item] | str],
    tools: Tools,
    *,
    seed: int = 0,
    batch_size: int = 8,
    none_mode: bool = True,
    speaker: str | int = 0,
    audio_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate the systems ``engines`` (name → ``Synthesizer``-like) on ``sets`` (name →
    phrases or "n/a (reason)"): ``{"sets": …, "systems": …}``. The first engine encodes the
    phrases. A mode's waves live only until its metrics are computed."""
    first = next(iter(engines.values()))
    info: dict[str, Any] = {}
    systems: dict[str, dict[str, Any]] = {name: {} for name in engines}
    for name, items in sets.items():
        if isinstance(items, str):
            info[name] = items
            for system in systems.values():
                system[name] = na(f"no set {name}")
            continue
        jobs, skipped = make_jobs(first, items, none_mode=none_mode)
        info[name] = {"n": len(jobs), "skipped": skipped, **unknown_tokens(jobs)}
        if not jobs:
            for system in systems.values():
                system[name] = na("no phrases left in the set")
            continue
        modes = [
            mode
            for mode in ("marked", "plain", "plain_none")
            if all(mode in job.utts for job in jobs)
        ]
        golds = [job.gold for job in jobs if job.gold is not None]
        if len(golds) < len(jobs):
            golds = []  # obedience is measured on fully marked sets only
        for system_name, engine in engines.items():
            block: dict[str, Any] = {}
            for mode in modes:
                takes = speak(engine, jobs, mode, seed=seed, batch_size=batch_size, speaker=speaker)
                tag = {"system": system_name, "set": name, "mode": mode}
                block[mode] = measure_mode(tools, tag, jobs, takes)
                if audio_dir is not None:
                    for job, take in zip(jobs, takes, strict=True):
                        wav = f"{_safe_name(job.item.id)}.wav"
                        path = audio_dir / system_name / name / mode / wav
                        write_wav(path, take.wave, tools.audio.sample_rate)
            if golds:
                block["obedience"] = _obedience(
                    tools, engine, golds, seed=seed, batch_size=batch_size, speaker=speaker
                )
            systems[system_name][name] = block
    return {"sets": info, "systems": systems}


def _obedience(
    tools: Tools, engine: Any, golds: Sequence[Utterance], **options: Any
) -> dict[str, Any] | str:
    """Share of deliberately wrong marks that the audio follows (``stress.obedience``)."""
    recognizer = tools.recognizer
    if isinstance(recognizer, str):
        return recognizer

    def obey() -> dict[str, Any]:
        wrong = stress.obedience_items(
            golds, lambda text: engine.encode(text, stressed=True), options["seed"]
        )
        spoken = engine.synthesize([utt for utt, _ in wrong], **options)
        items = [(utt, s.wave, w) for (utt, w), s in zip(wrong, spoken, strict=True)]
        return stress.obedience(recognizer, items, tools.audio.sample_rate)

    return tools.guard("obedience", obey)


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------


def _number(value: Any, pattern: str = "{:.2f}", scale: float = 1.0) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return "—" if math.isnan(number) else pattern.format(number * scale)
    return "—"


def _part(block: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(block, dict):
            return None
        block = block.get(key)
    return block


def summary_markdown(results: Mapping[str, Any]) -> str:
    """Human-readable report: one table per system, speed and what could not be computed."""
    model = results.get("model", {})
    lines = [f"# vocula-eval: {model.get('name', '')}", ""]
    lines.append(f"Model: `{model.get('dir', '')}`, step {model.get('step')}.")
    lines.append("")
    asrs = list(_part(results, "tools", "asr") or {})
    for system, sets in (results.get("systems") or {}).items():
        lines += [f"## {system}", ""]
        header = ["set", "mode", "n", *[f"CER {a}, %" for a in asrs]]
        header += ["stress (audio), %", "stress (text), %", "homographs (audio), %"]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for name, modes in sets.items():
            if not isinstance(modes, dict):
                lines.append(f"| {name} | {modes} |")
                continue
            for mode, block in modes.items():
                if mode == "obedience" or not isinstance(block, dict):
                    continue
                row = [name, mode, str(block.get("n", ""))]
                row += [_number(_part(block, "cer", a, "mean"), scale=100.0) for a in asrs]
                row += [
                    _number(_part(block, "stress", "audio", "accuracy"), "{:.1f}", 100.0),
                    _number(_part(block, "stress", "text", "accuracy"), "{:.1f}", 100.0),
                    _number(_part(block, "homographs", "audio", "accuracy"), "{:.1f}", 100.0),
                ]
                lines.append("| " + " | ".join(row) + " |")
            obey = _part(modes, "obedience", "accuracy")
            if obey is not None:
                lines.append(f"| {name} | obedience | | {_number(obey, '{:.1f}', 100.0)} % |")
        lines.append("")
    speed = results.get("rtf")
    lines += ["## Speed", ""]
    if isinstance(speed, dict):
        cpu = speed.get("cpu_rtf") or {}
        first = speed.get("first_audio_ms") or {}
        lines.append(
            "CPU RTF (threads → RTF): "
            + ", ".join(f"{k}: {_number(v, '{:.4f}')}" for k, v in cpu.items())
        )
        lines.append(
            "First audio, ms (chunk frames → ms): "
            + ", ".join(f"{k}: {_number(v, '{:.0f}')}" for k, v in first.items())
        )
        gpu = speed.get("gpu_rtf")
        if isinstance(gpu, dict):
            lines.append(
                "GPU RTF (batch → RTF): "
                + ", ".join(f"{k}: {_number(v, '{:.5f}')}" for k, v in gpu.items())
            )
    else:
        lines.append(str(speed))
    missing = sorted(set(_missing(results)))
    if missing:
        lines += ["", "## Not computed", ""]
        lines += [f"- `{path}`: {reason}" for path, reason in missing]
    return "\n".join(lines) + "\n"


def _missing(tree: Any, path: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    if isinstance(tree, str) and tree.startswith("n/a ("):
        return [(".".join(path), tree)]
    if isinstance(tree, dict):
        return [found for key, value in tree.items() for found in _missing(value, (*path, key))]
    return []


def _load_tool(make: Callable[[], Any], what: str) -> Any:
    """Create a recognizer; on failure return the reason as a string, for the report."""
    try:
        return make()
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as err:
        return na(f"{what}: {type(err).__name__}: {err}")


def jsonable(value: Any) -> Any:
    """NaN and numpy numbers → what any JSON parser reads (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def tools_device(requested: str) -> str:
    """``auto`` → ``cuda`` if torch sees a GPU, otherwise ``cpu``."""
    if requested != "auto":
        return requested
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def onnx_enhance_note(onnx_enhance: bool, enhance: bool) -> str | None:
    """Warning if the ONNX export's ``enhance`` (baked in by ``vocula-export --enhance``) differs
    from the evaluation's ``--enhance``; ``None`` — they match."""
    if bool(onnx_enhance) == bool(enhance):
        return None
    state = "on" if onnx_enhance else "off"
    return (
        f"vocula-eval: enhance is {state} in the ONNX export (vocula-export --enhance), "
        "but not for Vocula: "
        "the ONNX and Vocula rows are synthesized differently (see options.onnx.enhance)"
    )


def load_tools(
    cfg: Config,
    *,
    no_asr: bool = False,
    recognizer: str | None = None,
    normalizer: str = "vocula",
    device: str = "cpu",
) -> Tools:
    """Recognizers for the evaluation; a missing one becomes "n/a (reason)"."""
    tools = Tools(audio=cfg.audio, normalizer=normalizer)
    if no_asr:
        tools.asrs = {STT: na("off: --no-asr")}
        tools.recognizer = na("off: --no-asr")
        return tools
    tools.asrs[STT] = _load_tool(asr_metrics.ServiceASR, "transcription service")
    if recognizer == "none":
        tools.recognizer = na("off: --recognizer none")
    else:
        from ..data.align import PhoneRecognizer

        model_name = recognizer or cfg.data.aligner
        tools.recognizer = _load_tool(
            lambda: PhoneRecognizer(model_name, device), "phone recognizer"
        )
    return tools


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vocula-eval", description="Vocula model evaluation: CER, stress, speed"
    )
    parser.add_argument("--model", required=True,
                        help="checkpoint directory or Hub repository owner/name[/dir]")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    parser.add_argument(
        "--sets", nargs="*", default=None,
        choices=DATASET_SETS,
        help=f"dataset splits (default: {' '.join(SETS)}, or none with --texts)",
    )  # fmt: skip
    parser.add_argument("--texts", type=Path, nargs="+", default=[], metavar="FILE",
                        help='files with your phrases, one per line ("+" marks are used too; '
                        "after a tab — the phrase in words)")  # fmt: skip
    parser.add_argument("--no-asr", action="store_true", help="no recognition: neither the "
                        "transcription service (CER) nor the phone recognizer (stress from "
                        "audio)")  # fmt: skip
    parser.add_argument("--recognizer", default=None, help="phone recognizer (default: "
                        "data.aligner from the config); none turns it off")  # fmt: skip
    parser.add_argument("--normalizer", default="vocula", help="normalizer of references and "
                        "hypotheses: vocula or a module with normalize() and latin()")  # fmt: skip
    parser.add_argument("--limit", type=int, default=None, help="first N phrases of each set")
    parser.add_argument("--voice", default=None, help="evaluation voice: this speaker's dataset "
                        "phrases, spoken in it (default: the model's first speaker)")  # fmt: skip
    parser.add_argument(
        "--prepared", default=None, help="prepared set instead of data.prepared_dir"
    )
    parser.add_argument("--device", default="cpu", help="synthesis device")
    parser.add_argument("--tools-device", default="auto", help="recognizer device; "
                        "auto: cuda if available")  # fmt: skip
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--onnx", type=Path, default=None, help="also evaluate a vocula-export export"
    )
    parser.add_argument("--int8", action="store_true", help="with --onnx: quantized graphs")
    parser.add_argument("--onnx-threads", type=int, default=0)
    parser.add_argument("--enhance", action="store_true",
                        help="synthesize with enhance: soft F0 limit, minimum pauses")  # fmt: skip
    parser.add_argument("--no-none-mode", action="store_true", help='skip the "no dictionary" mode')
    parser.add_argument("--no-rtf", action="store_true", help="do not measure speed")
    parser.add_argument("--rtf-repeats", type=int, default=3)
    parser.add_argument(
        "--save-audio", action="store_true", help="save the synthesized audio to out/audio"
    )
    parser.add_argument("--allow-frontend-mismatch", action="store_true")
    args = parser.parse_args(argv)
    names = [path.stem for path in args.texts]
    for path in args.texts:
        if not path.is_file():
            parser.error(f"--texts: no file {path}")
        if names.count(path.stem) > 1 or path.stem in DATASET_SETS:
            parser.error(f"--texts: the set name {path.stem!r} is taken, rename {path}")

    synth = Synthesizer(
        resolve_source(args.model),
        args.device,
        allow_frontend_mismatch=args.allow_frontend_mismatch,
        enhance=args.enhance,
    )
    cfg = synth.cfg
    if args.prepared is not None:
        cfg = cfg.replace(data={"prepared_dir": args.prepared})
    voice = args.voice if args.voice is not None else eval_voice(cfg)
    synth.speaker_index(voice)  # unknown voice — error before loading the tools
    engines: dict[str, Any] = {"vocula": synth}
    if args.onnx is not None:
        onnx = OnnxSynthesizer(
            args.onnx,
            int8=args.int8,
            threads=args.onnx_threads,
            check_frontend=not args.allow_frontend_mismatch,
        )
        onnx.speaker_index(voice)
        engines[onnx.name] = onnx
        note = onnx_enhance_note(onnx.tts.enhance, synth.enhance)
        if note is not None:
            print(note, file=sys.stderr)

    device = tools_device(args.tools_device)
    tools = load_tools(
        cfg, no_asr=args.no_asr, recognizer=args.recognizer,
        normalizer=args.normalizer, device=device,
    )  # fmt: skip

    chosen = args.sets if args.sets is not None else ([] if args.texts else list(SETS))
    sets: dict[str, list[Item] | str] = {}
    for name in chosen:
        try:
            sets[name] = load_set(name, cfg, limit=args.limit, voice=voice)
        except (FileNotFoundError, ImportError) as err:
            sets[name] = na(str(err))
    for path in args.texts:
        items = load_texts(
            path, args.limit, args.normalizer, cfg.model.languages, cfg.model.language
        )
        for name, part in (
            (path.stem, [item for item in items if item.marked is None]),
            (f"{path.stem}_marked", [item for item in items if item.marked is not None]),
        ):
            if part:
                sets[name] = part

    args.out.mkdir(parents=True, exist_ok=True)
    from ..model.count import count_parameters

    results: dict[str, Any] = {
        "format": FORMAT,
        "model": {
            "dir": str(args.model),
            "name": synth.meta.get("name", cfg.name),
            "step": synth.meta.get("step"),
            "frontend": synth.meta.get("frontend"),
            "params": count_parameters(synth.model),
        },
        "options": {
            "sets": list(sets),
            "limit": args.limit,
            "seed": args.seed,
            "device": args.device,
            "tools_device": device,
            "voice": voice,
            "normalizer": args.normalizer,
            "none_mode": not args.no_none_mode,
            "enhance": bool(synth.enhance),
            "onnx": {"dir": str(args.onnx), "int8": args.int8} if args.onnx else None,
        },
    }
    results |= evaluate(
        engines, sets, tools, seed=args.seed, batch_size=args.batch_size,
        none_mode=not args.no_none_mode, speaker=voice,
        audio_dir=args.out / "audio" if args.save_audio else None,
    )  # fmt: skip
    if args.no_rtf:
        results["rtf"] = na("off: --no-rtf")
    else:
        from .rtf import benchmark

        # a failed speed benchmark must not lose the metrics already computed
        results["rtf"] = tools.guard("speed", lambda: benchmark(synth, repeats=args.rtf_repeats))
    results["tools"] = tools.status()

    payload = json.dumps(jsonable(results), ensure_ascii=False, indent=2)
    (args.out / "results.json").write_text(payload + "\n", encoding="utf-8")
    summary = summary_markdown(results)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    with (args.out / "details.jsonl").open("w", encoding="utf-8") as handle:
        for row in tools.details:
            handle.write(json.dumps(jsonable(row), ensure_ascii=False) + "\n")
    print(summary)
    print(f"report: {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
