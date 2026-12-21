"""Check frozen force answers, retaining the original scoring and precommitted selection."""

import argparse
from pathlib import Path

from atompile import ani_labels

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--reference", type=Path, default=Path("artifacts/atompile/ani-reference"))
    p.add_argument("--frozen", type=Path, default=Path(".local/trial"))
    p.add_argument("--report", type=Path, default=Path("reports/curriculum.json"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/ani-labels"))
    p.add_argument("--lock", type=Path, default=Path("runs/continuation/gpt-oss/locked.json"))
    p.add_argument("--dev", action="store_true")
    args = p.parse_args()
    if args.dev and args.dest == p.get_default("dest"):
        p.error("Use a separate directory for the partial check")
    if not args.dev and not args.lock.is_file():
        p.error("Lock the primary validation winner before accessing the test questions")
    data = ani_labels.build(
        args.root, args.reference, args.report, args.frozen, args.dest, dev=args.dev
    )
    print(data["counts"])
