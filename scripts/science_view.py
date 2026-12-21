"""Build a standalone question viewer after checking each answer against its atomic evidence."""

import argparse
from pathlib import Path

from atompile.bench import build
from atompile.snapshot import Snapshot

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--evidence", type=Path, default=Path("artifacts/atompile/evidence"))
    p.add_argument("--test", type=Path, default=Path("runs/continuation/gpt-oss/test"))
    p.add_argument(
        "--validation-preview",
        action="store_true",
        help="Validation only, without test predictions",
    )
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/snapshots/v1/atompile"))
    p.add_argument(
        "--sha256", default="20b84e9d89e715a40861e1a9ba3f82c594bc3515b16da71b01a2a65a1e2d6122"
    )
    p.add_argument(
        "--historical",
        action="store_true",
        help="Reproduce original labels without the later site alignment",
    )
    args = p.parse_args()
    if (
        any(
            args.output.resolve().is_relative_to(d.resolve())
            for d in (args.snapshot, args.test, args.evidence)
        )
        or args.output.suffix.lower() != ".html"
    ):
        p.error("Write a new HTML document separate from the inputs")
    print(
        build(
            args.evidence,
            None if args.validation_preview else args.test,
            args.output,
            snapshot=None if args.historical else Snapshot(args.snapshot, sha256=args.sha256),
        ),
        "questions",
        args.output,
    )
