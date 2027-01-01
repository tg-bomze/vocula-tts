"""Language data downloaded on first use: dictionaries and models are not shipped in the package."""

from __future__ import annotations

import gzip
import hashlib
import os
import ssl
import sys
import tempfile
import urllib.request
import warnings
from pathlib import Path

from ..base import Asset

DATA_REPO = "bomze/vocula-data"
DATA_REVISION = "7bc0ab15bda4c7a4d4752f270c7a006c702ded70"
DATA_DIR_ENV = "VOCULA_DATA_DIR"
OFFLINE_ENV = "VOCULA_OFFLINE"
_TIMEOUT_S = 60.0
_checked: dict[Path, tuple[int, float]] = {}


class AssetError(RuntimeError):
    """A data file is missing and cannot be downloaded, or its content is wrong."""


def data_url(name: str) -> str:
    """Download URL of file ``name`` in the data repository at the pinned commit."""
    return f"https://huggingface.co/{DATA_REPO}/resolve/{DATA_REVISION}/{name}"


def data_asset(name: str, sha256: str, size: int, source: str) -> Asset:
    """An ``Asset`` stored in the data repository under ``name``."""
    return Asset(name=name, url=data_url(name), sha256=sha256, size=size, source=source)


def read_text(path: str | Path, encoding: str = "utf-8") -> str:
    """Text of a file; a ``.gz`` file is decompressed."""
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.decompress(path.read_bytes()).decode(encoding)
    return path.read_text(encoding=encoding)


def _hf_token() -> str | None:
    """Hugging Face token: ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` or the login token file."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(name, "").strip():
            return os.environ[name].strip()
    home = os.environ.get("HF_HOME", "").strip()
    token = (Path(home) if home else Path.home() / ".cache" / "huggingface") / "token"
    try:
        return token.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def data_dir() -> Path:
    """The data directory: ``VOCULA_DATA_DIR`` or the user cache ``.../vocula``."""
    explicit = os.environ.get(DATA_DIR_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    return (Path(cache).expanduser() if cache else Path.home() / ".cache") / "vocula"


def offline() -> bool:
    """Downloading is forbidden (``VOCULA_OFFLINE`` is set to a non-empty value other than 0)."""
    return os.environ.get(OFFLINE_ENV, "").strip().lower() not in ("", "0", "false", "no")


def _ssl_context() -> ssl.SSLContext:
    """Certificates from ``certifi`` if installed (Python on macOS often has none of its own)."""
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _size(size: int) -> str:
    return f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} KB"


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _verify(asset: Asset, path: Path) -> None:
    stat = path.stat()
    if _checked.get(path) == (stat.st_size, stat.st_mtime):
        return
    if stat.st_size != asset.size or _digest(path) != asset.sha256:
        raise AssetError(
            f"{path}: content does not match the expected {asset.name} (sha256 {asset.sha256}); "
            f"delete the file to download it again, or put the right one: {asset.url}"
        )
    _checked[path] = (stat.st_size, stat.st_mtime)


def instructions(asset: Asset, target: Path) -> str:
    """How to get the file by hand (for error messages)."""
    code = asset.name.split("/", 1)[0]
    return (
        f"data file {asset.name} is needed ({asset.source}). Download it: `vocula-download {code}` "
        f"(needs network) or by hand {asset.url} → {target}; the data directory is set by "
        f"{DATA_DIR_ENV}"
    )


def fetch(asset: Asset, directory: Path | None = None, *, quiet: bool = False) -> Path:
    """Download ``asset`` into ``directory`` (the data directory by default) unless it is already
    there; return its path. The content is checked before the file appears under its name."""
    target = (directory or data_dir()) / asset.name
    if target.is_file():
        _verify(asset, target)
        return target
    if offline():
        raise AssetError(instructions(asset, target) + f" (downloads are disabled: {OFFLINE_ENV})")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"vocula: downloading {asset.name} ({_size(asset.size)})", file=sys.stderr)
    headers = {"User-Agent": "vocula"}
    token = _hf_token() if asset.url.startswith("https://huggingface.co/") else None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(asset.url, headers=headers)
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".part-")
    try:
        sha = hashlib.sha256()
        size = 0
        with (
            os.fdopen(handle, "wb") as out,
            urllib.request.urlopen(request, timeout=_TIMEOUT_S, context=_ssl_context()) as response,
        ):
            for block in iter(lambda: response.read(1 << 20), b""):
                out.write(block)
                sha.update(block)
                size += len(block)
        if size != asset.size or sha.hexdigest() != asset.sha256:
            raise AssetError(
                f"{asset.url}: downloaded {size} bytes with sha256 {sha.hexdigest()}, expected "
                f"{asset.size} bytes and {asset.sha256}"
            )
        os.replace(temporary, target)
    except AssetError:
        raise
    except OSError as error:  # urllib errors are OSError
        hint = ""
        if getattr(error, "code", None) in (401, 403):
            hint = " (private data repository: set HF_TOKEN or run `hf auth login`)"
        raise AssetError(
            f"{instructions(asset, target)}; download failed: {error}{hint}"
        ) from error
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    _checked[target] = (target.stat().st_size, target.stat().st_mtime)
    return target


def locate(asset: Asset) -> Path:
    """Path to the data file, downloaded on first use (``AssetError`` if that is impossible)."""
    return fetch(asset)


def optional_text(asset: Asset, without: str) -> str:
    """Text of a file that only improves quality; an empty string with a warning if it is not
    available (``without`` says what gets worse)."""
    try:
        return read_text(locate(asset))
    except AssetError as error:
        warnings.warn(f"{without}: {error}", stacklevel=3)
        return ""
