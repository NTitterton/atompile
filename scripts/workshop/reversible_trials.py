"""Check whether load-share choices transfer to unsampled angles and shaft spacings."""

from argparse import ArgumentParser
from pathlib import Path

from nanollm.workshop import reversible_trials as t


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "pack", "check"))
    p.add_argument("--plan", required=True)
    p.add_argument("--root", type=Path, default=t.ROOT)
    p.add_argument("--delta", type=int, choices=t.scores.DELTAS)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reserve-gb", type=float, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--record", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if (args.action == "measure") != (args.delta is not None):
        p.error("Use a displacement only for measurement")
    if (args.action != "check") != (args.record or args.verify):
        p.error("Use record or verify for each measure and pack")
    if args.action == "measure":
        t.run(args.root, args.plan, args.delta, args.workers, args.verify, args.reserve_gb)
    else:
        check = args.action == "check"
        t.pack(None if check else args.root, args.plan, args.verify or check, args.reserve_gb)


if __name__ == "__main__":
    main()
