"""Reproduce the frozen diagnostic on eight practice drawings and two reorderings."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile.fetch import digest
from nanollm.workshop import marker_arithmetic as probe
from nanollm.workshop.indexed_fields import write_once

study = probe.study


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "repeat", "check"))
    p.add_argument("--checkpoints", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--guard", action="store_true")
    p.add_argument("--reserve-gb", type=float, default=10)
    args = p.parse_args(argv)
    if (args.mode == "check") != (args.checkpoints is None) or (args.mode == "record") != (
        args.sha256 is None
    ):
        p.error("Use --checkpoints with GPU runs and --sha256 with repeat and check")
    path = study.OUT
    if path.is_symlink() or (args.mode == "record") == path.exists():
        p.error("Use a new file for record and a verified one for repeat or check")
    if args.mode != "record":
        old = study.d.read(path, args.sha256)
        if old["source"] != probe.source():
            raise ValueError("Changed probe or implementation")
        study.check(old)
    if args.mode != "check":
        data = probe.run(args.checkpoints, args.guard)
        raw = study.d.encode(data)
        if len(raw) > study.d.LIMIT:
            raise ValueError("Oversized output")
        if args.mode == "record":
            probe.masked.cache.budget(path.parent, args.reserve_gb, len(raw))
        write_once(path, raw, args.mode == "repeat")
    pin = digest(path)
    doc = study.d.read(path, pin)
    print(path, pin, study.check(doc)["success"], flush=True)


if __name__ == "__main__":
    main()
