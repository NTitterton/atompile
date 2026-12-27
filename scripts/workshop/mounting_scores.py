"""Allocate a measured score change to three settings in all six replacement orders."""

import argparse
from pathlib import Path

from nanollm.rival import evaluation
from nanollm.workshop import fixed_gears
from nanollm.workshop import mounting_changes as study
from nanollm.workshop import mounting_effects as analysis


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixed-sha256", required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--fixed", type=Path, default=fixed_gears.FOLDER)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = analysis.measure(args.root, args.fixed, args.fixed_sha256)
    evaluation.publish(analysis.REPORT, report, verify_only=args.verify)
    for label, item in report["attribution"]["score"]["settings"].items():
        print(label, item["mean"], item["interval"])
    print(report["common"]["launches"], "passes shared by all eight builds")


if __name__ == "__main__":
    main()
