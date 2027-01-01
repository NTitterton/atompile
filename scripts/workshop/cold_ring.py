"""Reproduce the historical fit, register the lists, then screen or replay both arms."""

import argparse
from pathlib import Path

from nanollm.workshop import cold_ring as run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=("fit", "refit", "draw", "validate", *run.PHASES, "record", "verify", "check"),
    )
    parser.add_argument("--fit")
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=Path("runs/cold-ring"))
    parser.add_argument("--fields", type=Path, default=Path("runs/indexed-motion"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    args = parser.parse_args(argv)
    fit = args.step in ("fit", "refit")
    draw = args.step in ("draw", "validate")
    if bool(args.fit) != draw or bool(args.plan) != (not fit and not draw):
        parser.error("Use only --fit for the initial draw and only --plan for launch calculations")
    if fit:
        run.search.m.f.budget(run.f.FIT.parent, args.output_reserve_gb, run.h.LIMIT)
        run.prepare(args.step == "refit", True)
    elif draw:
        run.search.m.f.budget(run.h.PLAN.parent, args.output_reserve_gb, run.h.LIMIT)
        run.draw(args.fit, args.step == "validate")
    elif args.step in run.PHASES:
        run.measure(args.step, args.plan, args.root, args.fields, args.workers, args.reserve_gb)
    else:
        run.archive(args.step, args.plan, args.root, args.output_reserve_gb)


if __name__ == "__main__":
    main()
