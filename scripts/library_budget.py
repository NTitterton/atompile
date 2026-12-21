"""Seal all two-pitch rankings separately from the complete-cycle budget comparison."""

import argparse
from pathlib import Path

from nanollm.library import physical, screening

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["screen", "replay", "report", "verify"])
    p.add_argument("--root", type=Path, default=physical.ROOT)
    p.add_argument("--dest", type=Path, default=screening.ROOT)
    p.add_argument("--parent", type=Path, default=screening.PANEL)
    p.add_argument("--report", type=Path, default=screening.REPORT)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.stage in ("screen", "replay"):
        screening.screen(a.root, a.dest, a.workers if a.stage == "screen" else 0)
    else:
        report = screening.assess(a.root, a.dest, a.parent, a.report, verify=a.stage == "verify")
        for group in ("familiar", "reversed"):
            print(group, report[group]["comparisons"]["recommended_4-recommended_1"]["score"])
