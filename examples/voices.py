"""Voices, synthesis options and your own pronunciations.

    python examples/voices.py MODEL out_dir

A multi-speaker model (or a voice trained on top of the base, see docs/training.md) lists its
voices in ``tts.voices``; ``voice`` takes a name or an index.
"""

import sys
from pathlib import Path

from vocula import Vocula

model, out = sys.argv[1], Path(sys.argv[2])
# userdict: word -> pronunciation with "+" before the stressed vowel
tts = Vocula.load(model, userdict={"vocula": "в+окула"})
text = "Vocula читает этот текст. Вы ^придёте завтра?"  # "^" puts focus on a word
for voice in tts.voices:
    tts.save(text, out / f"{voice}.wav", voice=voice)
    tts.save(text, out / f"{voice}-slow.wav", voice=voice, speed=0.85, temperature=0.5, seed=1)
print(f"{len(tts.voices)} voices written to {out}")
