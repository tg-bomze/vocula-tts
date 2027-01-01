"""``vocula-download``: fetch language data in advance."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ..lang.base import Asset
from ..lang.common.assets import AssetError, data_dir, fetch
from . import languages as _languages


def assets_of(codes: Sequence[str] = (), *, optional: bool = True) -> list[Asset]:
    """Data files of languages ``codes`` (all registered languages if empty); ``optional`` adds
    the files that only improve quality (``Language.optional_assets``)."""
    chosen = codes or _languages.codes()
    out: list[Asset] = []
    for code in chosen:
        language = _languages.get(code)
        out.extend(language.assets)
        if optional:
            out.extend(language.optional_assets)
        if language.dictionary_asset is not None:
            out.append(language.dictionary_asset)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("languages", nargs="*", help="language codes (default: all)")
    parser.add_argument("--dir", type=Path, help="data directory (default VOCULA_DATA_DIR "
                        "or ~/.cache/vocula)")  # fmt: skip
    parser.add_argument("--list", action="store_true", help="only list the files")
    args = parser.parse_args(argv)
    try:
        items = assets_of(args.languages)
    except ValueError as error:
        parser.error(str(error))
    directory = args.dir or data_dir()
    if not items:
        print("the selected languages have no downloadable data")
        return
    for asset in items:
        if args.list:
            print(f"{directory / asset.name}\t{asset.size} bytes\t{asset.url}\t{asset.source}")
            continue
        try:
            path = fetch(asset, directory)
        except AssetError as error:
            print(f"error: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        print(path)


if __name__ == "__main__":
    main()
