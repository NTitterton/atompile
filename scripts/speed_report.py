"""Verify all high-speed simulations and publish one portable collection of machine data."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.speed import build, read

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/speed"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/speed"))
    p.add_argument("--report", type=Path, default=Path("reports/speed.json"))
    a = p.parse_args()
    data = build(
        a.root,
        a.dest,
        *(read(Path("configs") / (n + ".json")) for n in ("speed", "speed-search", "speed-test")),
    )
    atomic_json(a.report, data["report"])
    print(data["report"]["fast"]["contrasts"]["expanded_vs_anchor"])
