"""Frontend debug dump: ``python -m vocula.frontend "text"``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..homograph.choice import HOMOGRAPHS_HELP, MODE_ENV
from ..homograph.choice import parse as parse_homographs
from ..symbols import CHARS, PUNCT_CLASSES, SENT_TYPES
from ..types import Utterance
from .encode import STRESS_MODES, encode, normalize_text, stressed_text
from .fingerprint import fingerprint, fingerprint_full
from .languages import by_id
from .userdict import UserDict

_SOURCES: tuple[str, ...] = (
    *("—", '"+" mark', "letter ё", "one vowel", "dictionary", "homograph", "kk rule"),
)


def describe(utt: Utterance) -> str:
    """Tokens, words with hypotheses and syllables of one phrase, as text."""
    langs = utt.langs
    lines = [
        f"text:    {utt.text}",
        f"marked:  {stressed_text(utt)}",
        f"type:    {SENT_TYPES[utt.sent_type]}",
        f"chars:   {''.join(CHARS[int(i)] if int(i) > 3 else '·' for i in utt.chars)}",
        "",
        "  t  token  st  ln   word  syll  nucl  pos  punc←  punc→  variants",
    ]
    for t, symbol in enumerate(utt.symbols):
        w = int(utt.word[t])
        variants = ""
        if w >= 0 and int(utt.n_cand[w]) > 1:
            variants = " ".join(
                ("ˈ" if int(utt.var_stress[t, k]) else "") + _symbol(int(utt.var_ids[t, k]))
                for k in range(int(utt.n_cand[w]))
            )
        lines.append(
            f"{t:3d}  {symbol:<5}  {int(utt.stress[t]):2d}  {by_id(int(langs[t])).code:>2}  "
            f"{w:5d}  {int(utt.syll[t]):4d}  "
            f"{int(utt.nucleus[t]):4d}  {int(utt.word_pos[t]):3d}  "
            f"{PUNCT_CLASSES[int(utt.punct_prev[t])]:>5}  "
            f"{PUNCT_CLASSES[int(utt.punct_next[t])]:>5}  {variants}"
        )
    lines += ["", "words:"]
    for w, spelling in enumerate(utt.words):
        label = int(utt.label[w])
        readings = ", ".join(
            ("*" if k == label else "") + reading + (" [ё]" if int(utt.cand_yo[w, k]) else "")
            for k, reading in enumerate(utt.cand_text[w])
        )
        lines.append(
            f"{w:3d}  {spelling:<20} {_word_language(utt, w):<6} "
            f"{_SOURCES[int(utt.label_source[w])]:<13} "
            f"given={int(utt.given[w])}  {readings}"
        )
    lines += ["", "syllables: " + _syllables(utt)]
    if utt.unknown:
        lines.append("out of inventory: " + " ".join(utt.unknown))
    return "\n".join(lines)


def _word_language(utt: Utterance, w: int) -> str:
    """Languages of a word's phonemes: "ru", "kk" or "ru+kk" for a hybrid (stem + glued suffix)."""
    found = sorted({int(lang) for lang in utt.langs[utt.word == w]})
    return "+".join(by_id(lang).code for lang in found) or "—"


def _symbol(index: int) -> str:
    from ..symbols import SYMBOLS

    return SYMBOLS[index]


def _syllables(utt: Utterance) -> str:
    out: list[str] = []
    for t, symbol in enumerate(utt.symbols):
        if int(utt.syll[t]) < 0:
            continue
        same_word = t > 0 and utt.word[t - 1] == utt.word[t]
        if not same_word:
            out.append(" ")
        elif utt.syll[t - 1] != utt.syll[t]:
            out.append("-")
        out.append(("ˈ" if int(utt.stress[t]) else "") + symbol)
    return "".join(out).strip()


def _texts(path: Path) -> Iterator[str]:
    """File lines: plain text or JSONL with a ``text`` field (empty lines are skipped)."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield str(json.loads(line)["text"]) if line.startswith("{") else line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m vocula.frontend", description=__doc__)
    parser.add_argument("text", nargs="?", help="phrase")
    parser.add_argument(
        "--stressed", action="store_true", help='text is already stress-marked with "+"'
    )
    parser.add_argument(
        "--mode",
        choices=STRESS_MODES,
        default=None,
        help="stress mode (default dict; lite with --text-only)",
    )
    parser.add_argument(
        "--fold-yo", action="store_true", help="show the accentor «е» instead of «ё»"
    )
    parser.add_argument("--no-normalize", action="store_true", help="text cleanup only")
    parser.add_argument("--fingerprint", action="store_true", help="print the fingerprints")
    parser.add_argument(
        "--text-only", action="store_true", help="only the normalized stress-marked text"
    )
    parser.add_argument("--input", type=Path, help="file: text lines or JSONL with a text field")
    parser.add_argument("--output", type=Path, help="where to write JSONL (default stdout)")
    parser.add_argument("--lexicon", type=Path, help="user dictionary (=/TSV)")
    parser.add_argument(
        "--language",
        default="auto",
        help="text language: auto (detected per word) or a code from the language registry",
    )
    parser.add_argument(
        "--languages",
        help="model languages, comma-separated (ru,kk,en): candidates for auto; all if omitted",
    )
    parser.add_argument(
        "--homographs", default=None, metavar="LANG[=MODEL]",
        help=HOMOGRAPHS_HELP + "; for the lite mode",
    )  # fmt: skip
    args = parser.parse_args(argv)
    if args.homographs is not None:
        os.environ[MODE_ENV] = args.homographs
        try:
            parse_homographs(args.homographs)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if (args.text is None) == (args.input is None):
        parser.error("exactly one source is needed: text or --input")
    if args.input is not None and not args.text_only:
        parser.error("--input works only with --text-only")
    lexicon = UserDict.load(args.lexicon) if args.lexicon else None
    languages = args.languages.split(",") if args.languages else None
    if args.text_only:
        options: dict[str, Any] = {
            "userdict": lexicon, "language": args.language, "languages": languages,
        }  # fmt: skip
        mode = args.mode or "lite"
        if args.input is None:
            print(normalize_text(args.text, mode, **options))
            return
        out = args.output.open("w", encoding="utf-8") if args.output else sys.stdout
        try:
            for text in _texts(args.input):
                stressed = normalize_text(text, mode, **options)
                record = {"text": text, "text_stressed": stressed}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        finally:
            if out is not sys.stdout:
                out.close()
        return
    utt = encode(
        args.text,
        stressed=args.stressed,
        stress_mode=args.mode or "dict",
        fold_yo=args.fold_yo,
        normalize=not args.no_normalize,
        userdict=lexicon,
        language=args.language,
        languages=languages,
    )
    print(describe(utt))
    if args.fingerprint:
        print(f"\nfingerprint: {fingerprint()}")
        print(f"full file hash: {fingerprint_full()}")


if __name__ == "__main__":
    main()
