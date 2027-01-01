"""RUAccent v2 as the teacher of a Russian homograph model (docs/homographs.md).

    pip install "ruaccent>=2.0"
    vocula-homograph label ru phrases.jsonl --teacher examples/ruaccent_teacher.py:factory \
        --out labeled.jsonl

RUAccent reads a sentence and gives every homograph the probabilities of its readings; here they
are matched with the readings of the Vocula dictionary. Its models run on the CPU, one per worker
process, and are downloaded on first use: large is about 630 MB and takes 1.2 GB of memory in
each process, medium is 170 MB and 0.35 GB.
"""

import os
from concurrent.futures import ProcessPoolExecutor

MODEL = os.environ.get("RUACCENT_MODEL", "large")  # small | medium | large
WORKERS = int(os.environ.get("RUACCENT_WORKERS", "4"))
MIN_KNOWN = 0.5  # less probability on the readings of our dictionary: RUAccent means another word

_accent = None


def _load():
    global _accent
    from ruaccent import RUAccent

    _accent = RUAccent()
    _accent.load(model=MODEL, threads=1)


def _stress(reading):
    """Index of the stressed letter: after "+", otherwise «ё»."""
    return reading.index("+") if "+" in reading else reading.find("ё")


def _read(item):
    """One sentence: {(start, end): probability of each reading}."""
    text, homographs = item
    words = {(word["start"], word["end"]): word for word in _accent.analyze(text)}
    out = {}
    for start, end, readings in homographs:
        word = words.get((start, end), {})
        if not word.get("probs") or "ё" in text[start:end].lower():
            continue  # not a homograph for RUAccent, or the spelling already tells the reading
        mass = {}
        for reading, p in zip(word["cands"], word["probs"], strict=True):
            mass[_stress(reading)] = mass.get(_stress(reading), 0.0) + p
        known = [mass.get(_stress(reading), 0.0) for reading in readings]
        if sum(known) >= MIN_KNOWN:
            out[(start, end)] = [p / sum(known) for p in known]
    return out


class Teacher:
    def __init__(self):
        self.pool = ProcessPoolExecutor(WORKERS, initializer=_load)

    def probabilities_many(self, items):
        return list(self.pool.map(_read, items, chunksize=64))


def factory(device):
    return Teacher()
