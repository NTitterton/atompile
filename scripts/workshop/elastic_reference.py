"""Recover the four diagnostic states initially measured in temporary storage.

The reference solver hit its iteration limit. Preserve its readings as such
and require exact agreement with all original coordinates and force hashes.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from atompile.fetch import digest

if __package__:
    from . import flex_minima as path
else:
    import flex_minima as path

base = path.base


def replay(root, library, verify):
    if digest(library) != base.LIBRARY or digest(base.REFERENCE) != path.FIRST:
        raise ValueError("Changed force library or original measurement")
    if root.is_symlink() or shutil.disk_usage(root.parent).free < 12_010_000_000:
        raise ValueError("Unexpected storage or insufficient space")
    if not verify:
        root.mkdir(mode=0o700)
    if not root.is_dir():
        raise ValueError("Expected a stored calibration")
    _, stock = base.panel.data.c.stock()
    previous = json.loads(base.REFERENCE.read_bytes())
    computed = base.measure(library, stock.base, [0], root, repeat=verify)
    if computed != previous["reference"]:
        raise ValueError("Failed to reproduce all five initial points")
    print("matched all five state digests and readings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    replay(args.root, args.library, args.verify)
