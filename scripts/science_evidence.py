"""Publish complete source frame(s) for each science question, after checking every label."""

import argparse
from pathlib import Path

from atompile import evidence, tasks
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, default=Path(".local/trial"))
    p.add_argument("--data", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/evidence"))
    p.add_argument("--splits", nargs="+", choices=tasks.SPLITS, default=tasks.SPLITS)
    p.add_argument("--sources", nargs="+", default=[])
    p.add_argument("--verify", type=Path, help="Check a saved evidence folder or complete snapshot")
    p.add_argument("--report", type=Path, help="Save a short verification report")
    a = p.parse_args()
    if a.verify:
        result = evidence.verify(a.verify)
        if a.report:
            atomic_json(a.report, result)
        for split, details in result["contents"].items():
            print(split, details["questions"], "replayed from", details["unique_frames"], "frames")
        raise SystemExit(0)
    if a.report:
        p.error("--report requires --verify")
    if a.dest == p.get_default("dest") and (a.sources or set(a.splits) != set(tasks.SPLITS)):
        p.error("Use --dest for a subset")
    result = evidence.build(a.frozen, a.data, a.dest, splits=a.splits, selection=a.sources)
    for s, v in result["files"].items():
        print(
            s,
            v["rows"],
            "questions",
            v["unique_frames"],
            "frames",
            v["unique_atoms"],
            "atomic sites",
        )
