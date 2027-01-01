"""Synthesize a phrase into a wav file.

    python examples/speak.py MODEL "Привет! Как дела?" out.wav

MODEL is a checkpoint or export directory, or a Hugging Face Hub repository ``owner/name``.
"""

import sys

from vocula import Vocula

model, text, out = sys.argv[1], sys.argv[2], sys.argv[3]
tts = Vocula.load(model)
audio = tts.speak(text)  # float32 numpy array, tts.sample_rate Hz
print(f"{len(audio) / tts.sample_rate:.2f} s of audio, voices: {tts.voices}")
tts.save(text, out)
