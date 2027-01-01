"""Stream a long text: chunks arrive while the rest is still being synthesized.

    python examples/stream.py MODEL out.wav

Each chunk is a float32 numpy array; here they go to a wav file, but they could go to a sound
card or a network socket just as well.
"""

import sys
import time

import numpy as np

from vocula import Vocula

TEXT = (
    "Поезд отправляется с третьего пути через пятнадцать минут. "
    "Когда стемнело, мы развели костёр на берегу и долго слушали, как шумит река."
)

model, out = sys.argv[1], sys.argv[2]
tts = Vocula.load(model)
start = time.perf_counter()
chunks = []
for chunk in tts.stream(TEXT, chunk_frames=32):
    if not chunks:
        print(f"first chunk after {1000 * (time.perf_counter() - start):.0f} ms")
    chunks.append(chunk)
audio = np.concatenate(chunks)
print(f"{len(chunks)} chunks, {len(audio) / tts.sample_rate:.2f} s of audio")
tts.save(TEXT, out, stream=True)  # the same, written to the file chunk by chunk
