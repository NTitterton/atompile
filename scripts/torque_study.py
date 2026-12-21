"""Run or audit the constant input torque study with shared perturbations."""

import argparse
from pathlib import Path

from nanollm.transmission import torque_panel as panel

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=panel.ROOT)
    p.add_argument(
        "--compare-examples",
        type=Path,
        help="Check all exports against rebuilt atom positions and bonds",
    )
    p.add_argument("--arms", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true")
    group.add_argument(
        "--prepare",
        action="store_true",
        help="Check the geometry and conditions without simulating",
    )
    args = p.parse_args()
    cfg = panel.read(panel.PLAN)
    designs = panel.systems(cfg, args.compare_examples)
    plan = panel.study(cfg, designs)
    if args.prepare:
        print(len(designs), "designs", len(plan["cases"]), "installations")
    else:
        panel.collect(
            args.root, plan, designs, workers=0 if args.verify else args.workers, arms=args.arms
        )
