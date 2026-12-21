"""Prepare paired geometry questions and independently verify their force labels."""

import argparse
from pathlib import Path

from atompile import direction
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("make", "verify"))
    p.add_argument("--test", action="store_true")
    p.add_argument("--data", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--frozen", type=Path, default=Path(".local/trial"))
    p.add_argument("--config", type=Path, default=Path("configs/direction.json"))
    p.add_argument("--corpus", type=Path, default=Path("reports/curriculum.json"))
    p.add_argument("--output", type=Path, default=Path("artifacts/atompile/direction"))
    p.add_argument("--lock", type=Path, default=Path("runs/direction/locked.json"))
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.mode == "make":
        if a.test and not a.lock.is_file():
            p.error("First select the local force checkpoint on validation")
        direction.build(a.data, a.frozen, a.corpus, a.config, a.output, test=a.test)
    result = direction.check(
        a.output, test=a.test, replay=True, frozen=a.frozen if a.mode == "make" else None
    )
    for key, table in result["tables"].items():
        print(
            key,
            table["rows"],
            "verified",
            len(table["sources"]),
            "sources",
            table["compositions"],
            "compositions",
        )
    if a.report:
        atomic_json(a.report, {k: v for k, v in result.items() if k != "sampling"})
