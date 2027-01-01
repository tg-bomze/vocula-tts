"""Where a model comes from: a local directory or a Hugging Face Hub repository."""

from __future__ import annotations

import re
from pathlib import Path

_HUB = re.compile(r"[A-Za-z0-9][\w.-]*(?:/[\w.-]+)+(?:@[\w./-]+)?")


def is_hub_source(source: str | Path) -> bool:
    """Whether ``source`` names a Hub repository: ``owner/name…`` and not an existing path."""
    if isinstance(source, Path) or Path(source).expanduser().exists():
        return False
    return _HUB.fullmatch(source) is not None


def resolve_source(
    source: str | Path, *, revision: str | None = None, token: str | bool | None = None
) -> Path:
    """Model directory for ``source``: an existing path as is, otherwise a Hub repository
    downloaded to the Hugging Face cache (only the needed directory of it)."""
    path = Path(source).expanduser()
    if path.exists():
        return path
    if not is_hub_source(source):
        raise FileNotFoundError(f"{source}: no such model directory")
    name, _, pinned = str(source).partition("@")
    parts = name.split("/")
    repo, sub = "/".join(parts[:2]), "/".join(parts[2:])

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import (
        GatedRepoError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        local = snapshot_download(
            repo,
            revision=revision or pinned or None,
            token=token,
            allow_patterns=[f"{sub}/*"] if sub else None,
        )
    except (RepositoryNotFoundError, GatedRepoError) as err:
        raise FileNotFoundError(
            f"{source}: neither a local directory nor an accessible Hugging Face repository "
            "(a private one needs HF_TOKEN or `hf auth login`)"
        ) from err
    except RevisionNotFoundError as err:
        raise FileNotFoundError(f"{source}: no such revision in the repository {repo}") from err
    except LocalEntryNotFoundError as err:
        raise FileNotFoundError(
            f"{source}: not a local directory, and the Hugging Face Hub is unreachable "
            "while the repository is not in the cache"
        ) from err
    root = Path(local) / sub
    if not root.is_dir():
        raise FileNotFoundError(f"{source}: no directory {sub!r} in the repository {repo}")
    return root
