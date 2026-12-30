"""Build or audit the Load Feedback. Supply the earlier training and new test records when building."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from atompile.fetch import atomic_json
from nanollm.rival import league
from nanollm.workshop import feedback_archive as data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "audit"))
    p.add_argument("--folder", type=Path, default=data.FOLDER)
    p.add_argument("--root", type=Path, help="Raw repeated test measurements")
    p.add_argument("--companion", help="Trusted Pair Trial manifest digest")
    p.add_argument("--training", type=Path, help="Pair Trial snapshot")
    p.add_argument("--predictions", nargs=2, type=Path)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Trusted manifest digest")
    p.add_argument("--tables", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.action == "build":
        if (
            not args.root
            or not args.companion
            or not args.training
            or not args.predictions
            or args.sha256
            or args.tables
            or args.verify
            or any(q.exists() or q.is_symlink() for q in (args.folder, data.RECEIPT))
        ):
            p.error("Set --root, --training, --companion, --predictions and fresh output paths")
        args.folder.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.folder.parent) as tmp:
            data.a.m.f.budget(Path(tmp), args.reserve_gb, 1_900_000_000)
            target = Path(tmp) / data.NAME
            doc = data.prepare(target, args.root, args.training, args.companion, args.predictions)
            target.rename(args.folder)
        atomic_json(data.RECEIPT, doc)
        print(doc["sha256"])
        return
    if (
        not args.sha256
        or args.root
        or args.companion
        or args.training
        or args.predictions
        or args.tables
        and not args.verify
    ):
        p.error("Supply --sha256. Use --verify when comparing public tables")
    doc = data.check(args.folder, args.sha256, public=args.tables)
    league.ensure(data.PROOF, doc, verify=args.verify)
    print(doc["logits"], doc["comparisons"], doc["verified"])


if __name__ == "__main__":
    main()
