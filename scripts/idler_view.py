"""Assemble a local interactive three-rotor comparison after verifying the exported runs."""

import argparse
from pathlib import Path

from nanollm.transmission.view import write

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    write(a.folders, a.labels or [v.name for v in a.folders], a.output, a.report)
