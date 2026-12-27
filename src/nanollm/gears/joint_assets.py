"""Keep the optional tooth policies outside the wheel. Only 'joint fetch' contacts GitHub."""

from __future__ import annotations

import os
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import digest

from .joint_release import ESTIMATES, PLAYERS

REVISION = "965ac521d6537108a71360159c1e84a4d9c283ad"
TABLE = "examples/drive/joint-estimates.parquet"
FILES = {
    TABLE: (8_446_689, ESTIMATES),
    **{f"weights/joint-{k}.safetensors": (5_344_442, v["sha256"]) for k, v in PLAYERS.items()},
}


def cache():
    prefix = os.environ.get("XDG_CACHE_HOME")
    base = Path(prefix) if prefix and Path(prefix).is_absolute() else Path.home() / ".cache"
    return base / "nanollm" / "joint" / REVISION


def locate(root, key):
    """Prefer the original tree. Never replace a modified checkout file with a cached one."""
    if key not in FILES:
        raise ValueError("Unknown joint asset")
    local = root / key
    candidate = local if local.exists() or local.is_symlink() else cache() / key
    if candidate.is_symlink() or not candidate.is_file():
        raise FileNotFoundError(
            f"Missing regular file {key}. Run 'nanollm joint fetch' once or use the original checkout."
        )
    return candidate


def check(path, key):
    size, sha = FILES[key]
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != size
        or digest(path) != sha
    ):
        raise ValueError(f"Wrong size or SHA-256 at {path}")


def _download(key, dest):
    import httpx

    size, _ = FILES[key]
    url = f"https://raw.githubusercontent.com/NTitterton/atompile/{REVISION}/{key}"
    try:
        with httpx.stream(
            "GET", url, timeout=90, headers={"Accept-Encoding": "identity"}
        ) as response:
            response.raise_for_status()
            with dest.open("xb") as out:
                for data in response.iter_bytes(256 * 1024):
                    if out.tell() + len(data) > size:
                        raise ValueError(f"Excess data for {key}")
                    out.write(data)
    except httpx.HTTPError as err:
        raise OSError(f"Could not retrieve {key} at {REVISION}. {err}") from err


def obtain(root, *, verify=False, table_only=False):
    """Use unchanged local files when available. Publish newly checked bytes atomically."""
    selected = {}
    for key in [TABLE] if table_only else FILES:
        try:
            path = locate(root, key)
        except FileNotFoundError:
            if verify or (root / key).is_symlink():
                raise
            target = cache()
            path = target / key
            if (
                path.is_symlink()
                or path.exists()
                or not path.parent.resolve().is_relative_to(target.resolve())
            ):
                raise ValueError(f"Unexpected path in the joint cache at {path}") from None
            path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as scratch:
                part = Path(scratch) / "asset"
                _download(key, part)
                check(part, key)
                with suppress(FileExistsError):
                    os.link(part, path)
        check(path, key)
        selected[key] = path
    return selected
