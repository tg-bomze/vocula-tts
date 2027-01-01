"""Synthesize with the ONNX runtime (torch does not run at synthesis time).

    vocula-export --model CHECKPOINT --out export/base --int8
    python examples/onnx.py export/base out.wav

An export directory (``vocula.json`` + graphs) is picked up as ONNX by itself; ``int8=True``
uses the quantized graphs, ``threads`` limits onnxruntime threads.
"""

import sys

from vocula import Vocula

model, out = sys.argv[1], sys.argv[2]
tts = Vocula.load(model, backend="onnx", threads=1)
quantized = Vocula.load(model, backend="onnx", int8=True, threads=1) if len(sys.argv) > 3 else None
text = "В 2024 году з+амок открыли для гостей."  # "+" marks stress; unmarked words are guessed
tts.save(text, out)
if quantized is not None:
    quantized.save(text, sys.argv[3])
