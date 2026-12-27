"""Check the selection and all four panels before reading out the fixed-machine comparison."""

import argparse
from pathlib import Path

from nanollm.rival import evaluation as ev
from nanollm.workshop import permanent as study
from nanollm.workshop import permanent_results as metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument("--selection", type=Path, default=study.SEAL)
    p.add_argument("--sha256", required=True)
    p.add_argument("--report", type=Path, default=metrics.REPORT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    doc = metrics.measure(a.root, a.selection, a.sha256)
    ev.publish(a.report, doc, verify_only=a.verify)
    print(doc["primary"])


if __name__ == "__main__":
    main()
