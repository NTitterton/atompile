"""Build the private two-phase tables or reveal only the planned single substitutions."""

import argparse
from pathlib import Path

from nanollm.workshop import combination_forces as f


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["tables", "probes"])
    p.add_argument("--root", type=Path, default=Path("runs/combination-tables"))
    p.add_argument("--plan", required=True)
    p.add_argument("--training", type=Path, default=f.sweep.DEFAULT)
    p.add_argument("--tables")
    p.add_argument("--fits", nargs=2)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=1)
    p.add_argument("--output-reserve-gb", type=float, default=1)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--record", action="store_true")
    opts.add_argument("--verify", action="store_true")
    args = p.parse_args()
    f.a.m.f.budget(f.REPORT.parent, args.output_reserve_gb, 20_000_000)
    if args.mode == "tables":
        if args.fits or args.tables:
            p.error("Keep the table recording separate from revealing observations")
        f.run(args.root, args.plan, args.workers, args.reserve_gb, args.verify)
        if args.verify:
            f.validate(args.root, args.plan, f.digest(f.REPORT))
    else:
        models = f.models(args.fits)
        report = f.reveal(args.root, args.training, args.plan, args.tables, models, args.verify)
        f.sweep.record(f.b.OBS, report, args.verify)
        f.b.observations("test", f.digest(f.b.OBS))


if __name__ == "__main__":
    main()
