"""Freeze the two-mount S16–S32 comparison with complete part geometries."""

import argparse
from pathlib import Path

from atompile import large
from nanollm.gears.tournament import save

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("runs/large-cycles"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/large"))
    p.add_argument("--report", type=Path, default=Path("reports/large.json"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify and not a.report.is_file():
        p.error("Missing comparison")
    report = large.check(a.dest)["report"] if a.verify else large.build(a.source, a.dest)
    save(a.report, report)
    print(report["rows"], report["steps"], report["primary"])
