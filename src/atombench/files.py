"""Read the same assets from a checkout, the nanoLLM wheel or the standalone zipapp."""

from __future__ import annotations

import hashlib
import json
import stat
from functools import cache
from importlib.resources import files
from pathlib import Path

from .pins import SHA256

MAX_BYTES = 4 * 1024**2
EXAMPLES = "examples/benchmark/"
CREDIT = "third_party/Diamond_Machine_Parts.LICENSE"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False
    ).encode()


def _get(name):
    if name.startswith("src/atompile/"):
        return files("atompile").joinpath(name.rsplit("/", 1)[1])
    package = files("atombench")
    bundled = package.joinpath("_data")
    if bundled.is_dir():
        target = bundled.joinpath(*name.split("/"))
        if name == CREDIT and not target.is_file():
            # The wheel shares one notice with AtomPile. The zipapp carries its own.
            return files("atompile").joinpath("_assets", *name.split("/"))
        return target
    if isinstance(package, Path) and package.parent.name == "src":
        return package.parent.parent.joinpath(name)
    raise ValueError("AtomBench package data are missing. Reinstall the complete release.")


def read(name):
    if name not in SHA256:
        raise ValueError(f"Unknown AtomBench input {name}")
    raw = _get(name).read_bytes()
    if digest(raw) != SHA256[name]:
        raise ValueError(f"Wrong SHA-256 for {name}. Use the original release.")
    return raw


@cache
def report(short):
    return json.loads(read(f"reports/{short}.json"))


def response(path):
    """Limit the input before handing rows to the original scorer."""
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Answer file exceeds 4 MiB")
    return raw


def write_new(folder, payload):
    """Never mix an old answer file into a new packet."""
    if any(Path(name).name != name or name in {"", "..", "."} for name in payload):
        raise ValueError("Expected simple file names")
    folder.mkdir(parents=True, exist_ok=False)
    for name, raw in payload.items():
        with (folder / name).open("xb") as handle:
            handle.write(raw)
    return {name: digest(raw) for name, raw in payload.items()}


def check_assets():
    for name in SHA256:
        read(name)
    return len(SHA256)
