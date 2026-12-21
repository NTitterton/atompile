"""Build or verify the support table, its fixed-axis references and paired summaries."""

import argparse
from pathlib import Path

from atompile import radial, torque
from atompile.fetch import atomic_json
from nanollm.transmission import radial_panel as study

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--motor", type=Path, default=torque.ROOT)
    p.add_argument("--dest", type=Path, default=radial.ROOT)
    p.add_argument("--report", type=Path, default=radial.REPORT)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        report = radial.validate(args.dest, args.motor)["report"]
    else:
        report = radial.build(args.dest, args.root, args.motor)
        if not args.report.exists():
            atomic_json(args.report, report)
    if report != study.read(args.report):
        raise ValueError("Different support report")
    print(report["trials"], report["steps"], report["largest_relative_error"])
    print(report["comparisons"]["adjusted-original"][str(report["settings"]["primary_n_m"])])
