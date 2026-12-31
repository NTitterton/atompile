"""Save and reproduce grouped training results using the original 512 gears alone."""

from __future__ import annotations

import argparse
import gzip

from atompile import protected_starts as game
from atompile.fetch import digest
from nanollm.workshop import motion_search as search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--reserve-gb", type=int, default=8)
    args = parser.parse_args()
    path = game.DEV
    tape = path.with_name(path.name + ".gz")
    if args.phase == "record":
        if any(f.is_symlink() or f.exists() for f in (path, tape)) or args.reserve_gb < 1:
            raise ValueError("Use new paths with a disk reserve")
        report, payload = game.development()
        raw = search.encode(payload)
        if len(raw) > game.LIMIT:
            raise ValueError("Archive too large")
        search.m.f.budget(path.parent, args.reserve_gb, game.LIMIT * 2)
        search.src.write_once(tape, gzip.compress(raw, mtime=0), False)
        search.src.write_once(path, search.encode(dict(**report, archive=digest(tape))), False)
    doc, _ = game.audit()
    print(path, digest(path), doc["wins"], doc["possible"], doc["maximum_protected"])
    for k, v in doc["details"].items():
        print(k, v["wins"], v["protected"], v["signed"])


if __name__ == "__main__":
    main()
