"""Test the locked surface cuts and matched-mass comparisons under opposed torques."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import edge_results as results
from atompile.fetch import digest

if __package__:
    from . import edge_trimming as search
else:
    import edge_trimming as search

s, op = search.study, search.op


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    p.add_argument("--plan", required=True)
    p.add_argument("--root", type=Path, default=s.ROOT)
    p.add_argument("--library", type=Path, default=op.rig.stationary.SHARED)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    for key in ("reserve-gb", "output-reserve-gb"):
        p.add_argument("--" + key, type=float, default=10)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        p.error("Use --record or --verify for pack")
    previous, plan = search.locked(args.plan)
    results.validate(plan, previous)
    parent = op.locked(s.s.OLD)
    if args.mode in ("measure", "repeat"):
        earlier, config = search.evidence()
        rebuilt, gears = search.finalists(earlier, config, search.archive(None, False))
        if rebuilt != plan:
            raise ValueError("Different cut sequences")
        op.sweep(args, gears)
        return
    if args.record:
        if s.RESULT.exists() or s.RESULT.is_symlink():
            raise ValueError("Need fresh destination")
        op.rig.f.budget(s.PLAN.parent, args.output_reserve_gb, op.LIMIT * 2)
    raw = op.collect(args.root, args.plan, plan["roster"]) if args.mode == "pack" else None
    entries = op.archive(s.RAW, raw, args.record)
    if any(row["plan"] != args.plan or row["name"] != k for k, row in entries.items()):
        raise ValueError("Different observation labels")
    controls = op.cycles.s.validate(s.s.RESULT, plan["previous"])
    stats = results.grade(plan, previous, controls, entries, parent["fields"], parent["limits"])
    report = dict(
        version="edge-trimming-1",
        rules=s.api.RULES,
        plan=args.plan,
        previous=plan["previous"],
        raw=digest(s.RAW),
        script=digest(Path(__file__)),
        grading=digest(Path(results.__file__)),
        **stats,
    )
    op.write_once(s.RESULT, search.encode(report), not args.record)
    print("trimmed", stats["trimmed"], digest(s.RESULT), flush=True)


if __name__ == "__main__":
    main()
