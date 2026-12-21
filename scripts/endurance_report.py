"""Measure timestep convergence and survival of previously selected designs."""

import argparse
from pathlib import Path

from atompile.endurance import build
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tooth", type=Path, default=Path("runs/tooth"))
    p.add_argument("--root", type=Path, default=Path("runs/endurance"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/endurance"))
    p.add_argument("--report", type=Path, default=Path("reports/endurance.json"))
    args = p.parse_args()
    info = build(args.tooth, args.root, args.dest)
    atomic_json(args.report, info)
    for key, v in info["robust"].items():
        print(
            key,
            "stable",
            v["passed_three_steps"],
            "including long tests",
            v["passed_three_steps_and_ten_turns"],
            "finished",
            v["extension"]["survived_each_turn"],
        )
