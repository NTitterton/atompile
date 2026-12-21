"""Report grouped comparisons and single-step contact energy changes."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.directions.analysis import evaluate

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--study", type=Path, default=Path("runs/direction"))
    p.add_argument("--questions", type=Path, default=Path("artifacts/atompile/direction"))
    p.add_argument("--diagnostic", type=Path, default=Path("runs/steps"))
    p.add_argument("--electrons", type=Path, default=Path("runs/electrons"))
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    report = evaluate(a)
    path = a.report or Path("reports") / (
        "direction-baselines.json" if a.validation else "direction.json"
    )
    atomic_json(path, report)
    for k, v in report["validation_controls"]["all"].items():
        print(k, v["correct"], v["rows"], v["alignment"])
    if not a.validation:
        for k, v in report["paired_alignment"].items():
            print(k, v)
