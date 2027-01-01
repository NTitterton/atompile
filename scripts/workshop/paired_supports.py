"""Release answer-free support menus and only the training partition's margins."""

from __future__ import annotations

import argparse
import math
import shutil

from atompile import paired_supports as study


def process(inventory, create, reserve):
    q, t = study.build(inventory)
    study.validate(q, t)
    files = {study.QUESTIONS: study.encode(q), study.TRAINING: study.encode(t)}
    if any(
        len(b) > study.LIMIT or p.is_symlink() or p.exists() == create for p, b in files.items()
    ):
        raise ValueError("Create fresh files or verify an existing pair")
    if create:
        if (
            not math.isfinite(reserve)
            or reserve < 1
            or shutil.disk_usage(study.QUESTIONS.parent).free < reserve * 1e9 + 2 * study.LIMIT
        ):
            raise ValueError("Disk reserve")
        for path, raw in files.items():
            with path.open("xb") as f:
                f.write(raw)
    if any(path.read_bytes() != raw for path, raw in files.items()):
        raise ValueError("Changed menus or training responses")
    return study.stamp(q), study.stamp(t)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify", "check"))
    parser.add_argument("--inventory")
    parser.add_argument("--questions")
    parser.add_argument("--training")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    if args.mode == "check":
        if not args.questions or not args.training:
            parser.error("Supply questions and training digests")
        first, second = args.questions, args.training
    else:
        if not args.inventory:
            parser.error("Supply the inventory digest")
        first, second = process(args.inventory, args.mode == "record", args.reserve_gb)
    q, _ = study.locked(first, second)
    print(first, second)
    print(q["counts"])


if __name__ == "__main__":
    main()
