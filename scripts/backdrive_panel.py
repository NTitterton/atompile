"""Measure the drive orders on the same installation or audit the saved comparisons."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from nanollm.gears import reversing as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--report", type=Path, default=study.REPORT)
    p.add_argument("--archive", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument(
        "--portable", type=Path, help="Recompute the report from an exported gzip file alone"
    )
    a = p.parse_args()
    if a.portable:
        if a.archive:
            p.error("Use --archive after checking the simulator records")
        report = study.check_archive(a.portable, study.read(a.report))
    else:
        protocol = study.recipe(study.read(study.PLAN))
        rows = study.collect(a.root, protocol, a.workers, a.verify)
        report = study.summarize(protocol, rows)
        if a.verify or a.report.exists():
            if study.read(a.report) != report:
                raise ValueError("Unexpected backdrive result")
        else:
            atomic_json(a.report, report)
        if a.archive:
            study.archive(a.archive, protocol, rows)
    print(report["trials"], "trials", report["steps"], "steps")
    for name, row in report["results"].items():
        print(name, *(row[src]["warm"]["passed"] for src in study.PARTS), row["both"])
    print("Primary", report["comparisons"]["staggered_minus_aligned"]["S16"])


if __name__ == "__main__":
    main()
