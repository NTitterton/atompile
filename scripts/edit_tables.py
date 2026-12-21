"""Verify and package the original and fresh comparisons of tooth selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import edits
from nanollm.library import physical

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assembly", type=Path, default=physical.ASSEMBLY)
    p.add_argument("--library", type=Path, default=edits.LIBRARY)
    p.add_argument("--dest", type=Path, default=edits.DEFAULT)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--original", action="store_true", help="Dry run using the first grid only")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        receipt = edits.validate(args.dest, args.assembly, args.library)
    else:
        receipt = edits.build(args.dest, args.assembly, args.library, original=args.original)
    for name, info in receipt["files"].items():
        print(name, info["rows"], info["sha256"])
