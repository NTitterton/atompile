"""Measure all seven interleaved sets of angles and verify the exact same responses."""

import argparse
from pathlib import Path

from nanollm.workshop import angle_tables as m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "measure", "repeat", "pack"))
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    p.add_argument("--root", type=Path, default=m.ROOT)
    p.add_argument("--prior", type=Path, default=m.s.DEFAULT)
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--output-reserve-gb", type=float, default=10)
    p.add_argument("--plan")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=len(m.JOBS))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    document = args.mode in ("plan", "pack")
    if (args.mode == "plan") == bool(args.plan) or document != (args.verify or args.record):
        p.error("Supply --plan after planning. Use --record or --verify for plan and pack.")
    if (
        not 0 <= args.start < args.end <= len(m.JOBS)
        or document
        and (args.start or args.end != len(m.JOBS))
    ):
        p.error("A subrange is only valid for measurements")
    if document:
        m.a.m.f.budget(m.PLAN.parent, args.output_reserve_gb, 2_000_000)
        if args.mode == "plan":
            m.s.record(m.PLAN, m.plan(), args.verify)
        else:
            m.s.record(m.TABLES, m.collect(args.root, args.prior, args.plan), args.verify)
    else:
        m.sealed(args.plan)
        m.sweep(args)


if __name__ == "__main__":
    main()
