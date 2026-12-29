"""Test every load-path finalist on both senses of each opposing pair of sectors."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import path_results as api
from atompile.fetch import digest

if __package__:
    from . import path_search as design
else:
    import path_search as design

s, op = design.s, design.op


def recovery(plan, pin, parent):
    old = design.archive(None, False)
    if plan != design.finalists(design.evidence(), old):
        raise ValueError("Changed selection")
    gears = {key: design.recover(row)[1] for key, row in sorted(plan["nominees"].items())}
    if op.fixtures(gears) != parent["fields"] or pin != digest(s.PLAN):
        raise ValueError("Changed physical inputs")
    return gears


def summary(plan, pin, parent, entries):
    if any(r["plan"] != pin or r["name"] != k for k, r in entries.items()):
        raise ValueError("Incorrect state labels")
    return dict(
        version="load-paths-1",
        rules=s.PIN,
        plan=pin,
        raw=digest(s.RAW),
        script=digest(Path(__file__)),
        grading=digest(Path(api.__file__)),
        **api.report(plan, entries, parent["fields"], parent["limits"]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("measure", "repeat", "pack", "check"))
    cli.add_argument("--plan", required=True)
    cli.add_argument("--root", type=Path, default=s.ROOT)
    cli.add_argument("--library", type=Path, default=op.rig.stationary.SHARED)
    cli.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    cli.add_argument("--reserve-gb", type=float, default=10)
    cli.add_argument("--output-reserve-gb", type=float, default=10)
    g = cli.add_mutually_exclusive_group()
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if (args.mode == "pack") != (args.record or args.verify):
        cli.error("Use --record or --verify for pack")
    q = design.locked(args.plan)
    parent = op.locked(s.OLD)
    api.verify(q)
    if args.mode in ("measure", "repeat"):
        op.sweep(args, recovery(q, args.plan, parent))
        return
    if args.record:
        op.rig.f.budget(s.PLAN.parent, args.output_reserve_gb, 2 * op.LIMIT)
        if s.RESULT.is_symlink() or s.RESULT.exists():
            cli.error("Use an unused result path")
    raw = op.collect(args.root, args.plan, q["roster"]) if args.mode == "pack" else None
    entries = op.archive(s.RAW, raw, args.record)
    result = summary(q, args.plan, parent, entries)
    op.write_once(s.RESULT, op.encode(result), not args.record)
    print(digest(s.RESULT))


if __name__ == "__main__":
    main()
