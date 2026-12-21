"""Replay the idler game and decisions, report matched tests and export typed rows."""

import argparse
from pathlib import Path

from atompile import idler
from atompile.fetch import atomic_json, digest
from nanollm.transmission import play

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=play.RUNS)
    p.add_argument("--dest", type=Path, default=idler.ROOT)
    p.add_argument("--report", type=Path, default=Path("reports/idler.json"))
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check archived matches, policies and decisions without running the native simulator",
    )
    a = p.parse_args()
    if a.verify:
        _, _, report = idler.audit(a.dest, digest(play.parts.REFERENCE))
        if digest(a.report) != digest(a.dest / "report.json"):
            raise ValueError("Report differs from the archived result")
    else:
        report = idler.build(a.root, a.dest)
        atomic_json(a.report, report)
    print(report["counts"])
    for name, rec in report["results"]["arms"].items():
        print(name, rec["passed"], rec["attempts"], round(rec["credit"], 4))
    print(report["results"]["comparisons"]["model_play_vs_uniform_play"]["credit"])
