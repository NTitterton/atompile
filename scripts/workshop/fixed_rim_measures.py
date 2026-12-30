"""Test the precommitted rims on new angles and signed loads, with a separate reverse repeat."""

import argparse
from pathlib import Path

from nanollm.workshop import fixed_rim_measures as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "measure", "repeat", "pack", "check"))
    parser.add_argument("--designs", required=True)
    parser.add_argument("--plan")
    parser.add_argument("--root", type=Path, default=Path("runs/fixed-rim"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=study.N)
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--output-reserve-gb", type=float, default=10)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if (args.phase in ("plan", "pack")) != (args.record or args.verify):
        parser.error("Use --record or --verify for the plan and final pack only")
    if args.phase not in ("measure", "repeat") and (args.start, args.end) != (0, study.N):
        parser.error("Use complete intervals outside measurement")
    if args.phase in ("plan", "pack"):
        study.a.m.f.budget(study.PLAN.parent, args.output_reserve_gb, 9_000_000)
    if args.phase == "plan":
        if args.plan is not None:
            parser.error("Do not specify --plan while constructing the roster")
        info = study.plan(args.designs)
        study.study.sweep.record(study.PLAN, info, args.verify)
        print(len(info["geometries"]), sum(len(q["words"]) for q in info["jobs"]))
        return
    if not args.plan:
        parser.error("Supply --plan after checking the roster")
    if args.phase in ("measure", "repeat"):
        doc = study.fixed(args.designs, args.plan)
        study.run(
            args.root,
            doc,
            args.workers,
            args.phase == "repeat",
            args.reserve_gb,
            args.start,
            args.end,
        )
        return
    from nanollm.workshop import fixed_rim_scores

    if args.phase == "pack":
        stamp = fixed_rim_scores.pack(args.root, args.designs, args.plan, args.verify)
    else:
        stamp = fixed_rim_scores.check(args.designs, args.plan)
    print(stamp["primary"])


if __name__ == "__main__":
    main()
