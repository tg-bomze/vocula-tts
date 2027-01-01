"""Entry point of the service: ``vocula-serve`` or ``python -m vocula.serve``."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence

os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")  # check CUDA without initializing it


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="vocula-serve",
        description="HTTP service with an OpenAI-compatible speech API. It has no options: "
        "settings come from environment variables (serve/.env.example), MODEL_PATH is required.",
    ).parse_args(argv)
    from .config import Settings
    from .server import run

    try:
        settings = Settings.from_env()
    except (ValueError, FileNotFoundError) as error:
        print(f"vocula-serve: {error}", file=sys.stderr)
        return 2
    return run(settings.resolve_workers(settings.resolve_device()), settings.log_level)


if __name__ == "__main__":
    raise SystemExit(main())
