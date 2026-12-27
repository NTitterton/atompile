"""Estimate reliability under motor torque and pair with the fixed-speed recordings."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json, digest
from nanollm.gears.mount_report import compare_lock
from nanollm.rival import package
from nanollm.workshop import constant_motor as motor
from nanollm.workshop import constant_results as analysis
from nanollm.workshop import fixed_gears


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=motor.ROOT)
    cli.add_argument("--fixed-gears", type=Path, default=fixed_gears.FOLDER)
    cli.add_argument("--fixed-sha256", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    doc = analysis.measure(args.root, args.fixed_gears, args.fixed_sha256)
    report = analysis.REPORT
    if args.verify or report.exists():
        compare_lock(package.read(report), doc)
    else:
        atomic_json(report, doc)
    print(report, digest(report), doc["launches"], doc["samples"])
    print(doc["panels"]["test"]["paired"]["trained-original"]["complete"])


if __name__ == "__main__":
    main()
