"""Measure the diversity, reward variation and realized gains in repair training."""

import argparse
from pathlib import Path

from atompile.snapshot import Snapshot
from nanollm.rival import league
from nanollm.workshop import assess, contrast, experience, study


def read(db):
    def rows(name, cols):
        for batch in db.batches(name, "train", columns=cols):
            yield from batch.to_pylist()

    return contrast.analyze(rows("decisions", contrast.PARENTS), rows("replies", contrast.CHILDREN))


def local(training):
    origin, _ = assess.preparation(training, load=False)
    parents, replies = [], []
    for _, data in experience.trajectory(training / "league", origin):
        parents.extend(data["decisions"].select(contrast.PARENTS).to_pylist())
        replies.extend(data["replies"].select(contrast.CHILDREN).to_pylist())
    return contrast.analyze(parents, replies)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", type=Path, default=study.ROOT)
    p.add_argument("--report", type=Path, default=Path("reports/repair-contrast.json"))
    p.add_argument("--dataset", type=Path, default=Path("artifacts/experiments/repairs"))
    p.add_argument("--dataset-sha256")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.dataset_sha256:
        data = read(Snapshot(a.dataset, sha256=a.dataset_sha256))
    else:
        data = local(a.training)
    league.ensure(a.report, data, verify=a.verify)
    print(data["total"])


if __name__ == "__main__":
    main()
