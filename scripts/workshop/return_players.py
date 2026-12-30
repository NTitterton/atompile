"""Propose return repairs without querying the force simulator."""

import argparse
from pathlib import Path

from nanollm.workshop import return_players as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("record", "repeat", "check"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.stage == "check":
        pin = p.digest(p.PICKS)
    else:
        if not args.root or not args.checkpoints:
            parser.error("Both --root and --checkpoints are required for inference")
        pin = p.submit(
            args.root,
            args.checkpoints,
            args.plan,
            reverse=args.stage == "repeat",
            guard=args.guard_service,
            reserve=args.reserve_gb,
        )
    _, report = p.locked(args.plan, pin)
    print(pin, report["primary"]["moves"], report["unique"], flush=True)


if __name__ == "__main__":
    main()
