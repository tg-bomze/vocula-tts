"""Static int8 quantization of the exported graphs and a loss report."""

from __future__ import annotations

import json
import logging
import math
import shutil
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..frontend.fingerprint import languages_of
from ..frontend.samples import samples
from . import runtime
from .onnx import ALLOWED_OPS, DSP_SCOPES, QUANT_OPS, graph_entry, write_meta
from .runtime import PLAN_INT8_FILE, RENDER_INT8_FILE, OnnxTTS

REPORT_FILE = "quantization.json"
QUANT_TYPES: tuple[str, ...] = ("Conv", "MatMul", "Gemm")
# Left in float: the DSP and envelope sharpening, exact math without model weights.
EXCLUDED_SCOPES: tuple[str, ...] = (*DSP_SCOPES, "/sharpen/")
# Renderer head in the render graph: int8 weights, float activations (see README.md).
WEIGHTS_ONLY: tuple[str, ...] = ("/heads/",)
_MEL_FFT, _MEL_HOP, _MEL_BINS = 1024, 256, 80
_LOG_FLOOR = 1e-5


# ============================================================================================
# Node selection and quantization
# ============================================================================================


def _weights(model: Any) -> dict[str, Any]:
    """Weight initializers of the graph: float with two or more axes."""
    import onnx

    return {
        tensor.name: tensor
        for tensor in model.graph.initializer
        if tensor.data_type == onnx.TensorProto.FLOAT and len(tensor.dims) >= 2
    }


def quantizable_nodes(path: str | Path, exclude: Sequence[str] = EXCLUDED_SCOPES) -> list[str]:
    """Layer node names: ``Conv``/``MatMul``/``Gemm`` with a constant weight, minus excluded ones.

    ``MatMul`` of two computed tensors (attention, upsampling weight matrices) is not included.
    """
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    weights = _weights(model)
    return [
        node.name
        for node in model.graph.node
        if node.op_type in QUANT_TYPES
        and any(name in weights for name in node.input)
        and not any(pattern in node.name for pattern in exclude)
    ]


def _store_int8(path: Path, patterns: Sequence[str], exclude: Sequence[str]) -> list[str]:
    """Weights of nodes whose names contain a substring from ``patterns`` and none from
    ``exclude``: float → int8 + ``DequantizeLinear`` (symmetric, per output column). Activations
    are left untouched."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    weights = _weights(model)
    done: list[str] = []
    added: list[Any] = []
    for node in model.graph.node:
        if node.op_type not in QUANT_TYPES or not any(p in node.name for p in patterns):
            continue
        if any(p in node.name for p in exclude):
            continue
        for name in node.input:
            if name not in weights:
                continue
            value = numpy_helper.to_array(weights[name]).astype(np.float32)
            # MatMul outputs are the last weight axis, Conv and Gemm outputs the first
            axis = value.ndim - 1 if node.op_type == "MatMul" else 0
            others = tuple(i for i in range(value.ndim) if i != axis)
            scale = np.maximum(np.abs(value).max(axis=others), 1e-12).astype(np.float32) / 127.0
            shape = [-1 if i == axis else 1 for i in range(value.ndim)]
            stored = np.clip(np.round(value / scale.reshape(shape)), -127, 127).astype(np.int8)
            model.graph.initializer.remove(weights.pop(name))
            model.graph.initializer.extend([
                numpy_helper.from_array(stored, name + "_int8"),
                numpy_helper.from_array(scale, name + "_scale"),
                numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), name + "_zero"),
            ])  # fmt: skip
            added.append(
                helper.make_node(
                    "DequantizeLinear",
                    [name + "_int8", name + "_scale", name + "_zero"],
                    [name],
                    name=node.name + "/weight_dq",
                    axis=axis,
                )
            )
            done.append(node.name)
    for node in reversed(added):
        model.graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return done


def _quantize_graph(
    source: Path,
    target: Path,
    feeds: Sequence[dict[str, NDArray[Any]]],
    exclude: Sequence[str],
    weights_only: Sequence[str],
    per_channel: bool,
) -> dict[str, Any]:
    """Quantize one graph on prepared input examples; return what was done to which nodes."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        def __init__(self) -> None:
            self.items: Iterator[dict[str, NDArray[Any]]] = iter(feeds)

        def get_next(self) -> dict[str, NDArray[Any]] | None:
            return next(self.items, None)

    layers = quantizable_nodes(source, exclude=())
    skipped = [name for name in layers if any(pattern in name for pattern in exclude)]
    kept = [name for name in layers if name not in skipped]
    floats = [name for name in kept if any(pattern in name for pattern in weights_only)]
    full = [name for name in kept if name not in floats]
    # the quantizer recommends preprocessing (shape inference) for every graph; not needed here:
    # nodes are selected explicitly and weight shapes are known
    previous = logging.root.level
    logging.root.setLevel(logging.ERROR)
    try:
        if not full:  # the quantizer would read an empty list as "all nodes"
            shutil.copyfile(source, target)
            return {
                "quantized": 0,
                "weights_only": _store_int8(target, weights_only, exclude),
                "excluded": skipped,
                "calibration_items": 0,
            }
        quantize_static(
            str(source),
            str(target),
            Reader(),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=list(QUANT_TYPES),
            nodes_to_quantize=full,
            per_channel=per_channel,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
    finally:
        logging.root.setLevel(previous)
    stored = _store_int8(target, weights_only, exclude) if floats else []
    return {
        "quantized": len(full),
        "weights_only": sorted(set(stored)),
        "excluded": skipped,
        "calibration_items": len(feeds),
    }


# ============================================================================================
# Metrics
# ============================================================================================


def log_mel(wave: NDArray[Any], sample_rate: int) -> NDArray[np.float64]:
    """Log-mel ``[frames, 80]`` (Hann window 1024, hop 256, HTK scale), for the report only."""
    wave = np.asarray(wave, dtype=np.float64)
    if wave.shape[0] < _MEL_FFT:
        wave = np.pad(wave, (0, _MEL_FFT - wave.shape[0]))
    count = 1 + (wave.shape[0] - _MEL_FFT) // _MEL_HOP
    index = np.arange(_MEL_FFT)[None, :] + _MEL_HOP * np.arange(count)[:, None]
    power = np.abs(np.fft.rfft(wave[index] * np.hanning(_MEL_FFT), axis=-1)) ** 2

    def mel(hz: NDArray[Any] | float) -> NDArray[Any]:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    edges = 700.0 * (10.0 ** (np.linspace(0.0, mel(sample_rate / 2.0), _MEL_BINS + 2) / 2595.0) - 1)
    freqs = np.fft.rfftfreq(_MEL_FFT, 1.0 / sample_rate)[None, :]
    low, mid, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    bank = np.maximum(0.0, np.minimum((freqs - low) / (mid - low), (high - freqs) / (high - mid)))
    return np.log(np.maximum(power @ bank.T, _LOG_FLOOR))


def _snr_db(reference: NDArray[Any], value: NDArray[Any]) -> float:
    noise = float(np.square(reference - value).sum())
    signal = float(np.square(reference).sum())
    return 10.0 * math.log10(max(signal, 1e-20) / max(noise, 1e-20))


def _mel_l1(reference: NDArray[Any], value: NDArray[Any], sample_rate: int) -> float:
    size = min(reference.shape[0], value.shape[0])
    a, b = log_mel(reference[:size], sample_rate), log_mel(value[:size], sample_rate)
    return float(np.abs(a - b).mean())


def fidelity(
    out_dir: str | Path,
    texts: Sequence[str],
    reference: OnnxTTS | None = None,
    *,
    check_frontend: bool = True,
) -> dict[str, float]:
    """Losses of the quantized graphs versus float on ``texts`` (means over phrases).

    ``reference`` is an already open float runtime for this directory (to avoid new sessions);
    ``check_frontend`` is that of ``OnnxTTS``.

    * ``plan_dur_match`` — share of tokens with the same duration; ``plan_frames_rel`` —
      relative difference in frame count; ``plan_unit_y_mae`` — unit vector deviation;
    * ``render_snr_db``, ``render_logmel_l1`` — int8 render versus float with the same
      float plan (pure decoder loss);
    * ``e2e_logmel_l1`` — both graphs int8 versus both float; phrases are cut to the common
      length, so with diverging durations this is an upper bound.
    """
    reference = reference or OnnxTTS(out_dir, check_frontend=check_frontend)
    quantized = OnnxTTS(out_dir, int8=True, check_frontend=check_frontend)
    rate = reference.sample_rate
    rows: dict[str, list[float]] = {}

    def add(key: str, value: float) -> None:
        rows.setdefault(key, []).append(float(value))

    for text in texts:
        for utt in reference.sentences(text):
            plan = reference.plan(utt)
            plan_q = quantized.plan(utt)
            wave = reference.render(plan, 0, plan.frames)
            add("plan_dur_match", float((plan.dur == plan_q.dur).mean()))
            add("plan_frames_rel", abs(plan_q.frames - plan.frames) / plan.frames)
            add("plan_unit_y_mae", float(np.abs(plan.unit_y - plan_q.unit_y).mean()))
            mixed = quantized.render(plan, 0, plan.frames)
            add("render_snr_db", _snr_db(wave, mixed))
            add("render_logmel_l1", _mel_l1(wave, mixed, rate))
            add("e2e_logmel_l1", _mel_l1(wave, quantized.render(plan_q, 0, plan_q.frames), rate))
    return {key: float(np.mean(values)) for key, values in rows.items()}


# ============================================================================================
# Putting it together
# ============================================================================================


def calibration_feeds(
    tts: OnnxTTS, texts: Sequence[str], chunk_frames: int = 32, max_chunks: int = 64
) -> tuple[list[dict[str, NDArray[Any]]], list[dict[str, NDArray[Any]]]]:
    """Input examples for both graphs from the texts: ``(plan, render)``.

    The render graph is calibrated on chunks of the same size streaming will use; at most
    ``max_chunks`` of all chunks are taken, evenly across phrases.
    """
    plans: list[dict[str, NDArray[Any]]] = []
    chunks: list[dict[str, NDArray[Any]]] = []
    for text in texts:
        for utt in tts.sentences(text):
            plans.append(tts.plan_feeds(utt))
            plan = tts.plan(utt)
            for start in range(0, plan.frames, chunk_frames):
                chunks.append(tts.render_feeds(plan, start, min(plan.frames, start + chunk_frames)))
    step = max(1, math.ceil(len(chunks) / max_chunks))
    return plans, chunks[::step]


# graphs that can be quantized (in export directory order)
INT8_GRAPHS: tuple[str, ...] = ("plan", "render")
# quantized by default: the render only. The plan runs once per phrase and decides durations
# and F0; in int8 they drift, while synthesis time is almost all spent in the render.
DEFAULT_INT8_GRAPHS: tuple[str, ...] = ("render",)


def quantize(
    out_dir: str | Path,
    texts: Sequence[str] | None = None,
    *,
    exclude: Sequence[str] = EXCLUDED_SCOPES,
    weights_only: Sequence[str] = WEIGHTS_ONLY,
    per_channel: bool = True,
    chunk_frames: int = 32,
    max_chunks: int = 64,
    graphs: Sequence[str] = DEFAULT_INT8_GRAPHS,
    check_frontend: bool = True,
) -> dict[str, Any]:
    """Quantize an export directory's graphs: ``plan.int8.onnx``, ``render.int8.onnx``, report.

    ``texts`` are the calibration and evaluation texts, by default the built-in sentences in the
    model's languages (``frontend.samples``): for a real model better pass about a hundred
    validation phrases (``vocula-export --texts``);
    ``exclude`` and ``weights_only`` are node name substrings (see README.md).
    ``graphs`` selects the graphs to quantize; the others point to their float file in the
    ``int8`` section. The default ``("render",)`` keeps the plan in float: durations and F0 are
    exactly those of the float export; ``("plan", "render")`` quantizes both.
    ``check_frontend=False`` accepts an export stamped with another frontend. Returns the
    report, which is also written to ``quantization.json``; the ``int8`` section is added to
    ``vocula.json``.
    """
    unknown = set(graphs) - set(INT8_GRAPHS)
    if unknown or not graphs:
        raise ValueError(f"int8 graphs {sorted(graphs)}; available: {INT8_GRAPHS}")
    target = Path(out_dir)
    meta = runtime.read_meta(target)
    meta.pop("int8", None)
    tts = OnnxTTS(target, check_frontend=check_frontend)
    if not texts:
        texts = samples(tts.text.get("language", "auto"), languages_of(meta)).texts
    plan_feeds, render_feeds = calibration_feeds(tts, texts, chunk_frames, max_chunks)
    report: dict[str, Any] = {"texts": len(texts), "per_channel": per_channel, "graphs": {}}
    entries: dict[str, Any] = {}
    jobs = (("plan", PLAN_INT8_FILE, plan_feeds), ("render", RENDER_INT8_FILE, render_feeds))
    for name, file, feeds in jobs:
        if name not in graphs:  # the graph stays float: the int8 section points to its file
            (target / file).unlink(missing_ok=True)  # drop a stale quantized file
            entries[name] = dict(meta["graphs"][name])
            report["graphs"][name] = {"fp32": meta["graphs"][name]["size"], "kept_float": True}
            continue
        source = target / meta["graphs"][name]["file"]
        nodes = _quantize_graph(source, target / file, feeds, exclude, weights_only, per_channel)
        entries[name] = graph_entry(target / file, ALLOWED_OPS | QUANT_OPS)
        before, after = meta["graphs"][name]["size"], entries[name]["size"]
        report["graphs"][name] = {
            "fp32": before,
            "int8": after,
            "ratio": after["bytes"] / before["bytes"],
            **nodes,
        }
    for name, entry in meta["graphs"].items():
        entries.setdefault(name, dict(entry))  # the plan of rising questions stays in float
    meta["int8"] = {"graphs": entries, "report": REPORT_FILE}
    write_meta(target, meta)  # fidelity reads the quantized graphs via the meta
    losses = fidelity(target, texts, tts, check_frontend=check_frontend)
    report["fidelity"] = meta["int8"]["fidelity"] = losses
    write_meta(target, meta)
    (target / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
