"""Choose the supervised subsets before fitting. Check them from training labels alone."""

import argparse
from pathlib import Path

from atompile.snapshot import Snapshot
from nanollm.rival import game, league
from nanollm.workshop import credit


def published(db):
    for t in db.batches("targets", "train"):
        yield from t.to_pylist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=game.RUNS)
    p.add_argument("--out", type=Path, default=credit.MASKS)
    p.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/rivals"))
    p.add_argument("--dataset-sha256")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    credit.sources()
    if args.dataset_sha256:
        rows = published(Snapshot(args.dataset, sha256=args.dataset_sha256))
    else:
        rows = credit.observations(args.root)
    result = credit.labels(rows)
    if args.verify and not args.out.is_file():
        p.error("Missing masks")
    league.store(args.out, result)
    print("Total", result["rows"], "in each", result["retained"], "shared", result["shared"])


if __name__ == "__main__":
    main()
