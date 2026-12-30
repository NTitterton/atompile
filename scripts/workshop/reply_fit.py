"""Train only on the original 1,024 games. Check the matched controls and each training objective."""

import argparse
from pathlib import Path

from nanollm.workshop import reply_audit as a


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("action", choices=("fit", "record", "verify"))
    cmd.add_argument("--mode", choices=a.rule.MODES)
    for arg in ("root", "labels", "checkpoints"):
        cmd.add_argument("--" + arg, type=Path, required=True)
    cmd.add_argument("--guard-service", action="store_true")
    cmd.add_argument("--reserve-gb", type=float, default=10)
    args = cmd.parse_args()
    if (args.action == "fit") != (args.mode is not None):
        cmd.error("Set one prompt mode only for training")
    m = a.model
    if args.action == "fit":
        parent = m.PARENTS[args.mode]
        prepared = m.prepare(args.mode, args.labels, args.checkpoints)
        m.train(
            args.mode,
            args.root / "best-reply" / args.mode,
            prepared,
            args.root / (parent + "-prefix"),
            args.root / (parent + "-models"),
            args.checkpoints,
            guard=args.guard_service,
            reserve=args.reserve_gb,
        )
        return
    info = a.report(args.root, args.labels, args.checkpoints)
    a.r.cache.budget(m.REPORT.parent, args.reserve_gb, 2_000_000)
    a.r.league.ensure(m.REPORT, info, verify=args.action == "verify")
    print(m.REPORT, m.digest(m.REPORT), flush=True)


if __name__ == "__main__":
    main()
