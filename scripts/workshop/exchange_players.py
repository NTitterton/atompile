"""Repeat the GPT-OSS decisions twice, then verify the recorded scores and controls."""

import argparse
from pathlib import Path

from nanollm.workshop import exchange_players as p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*p.STAGES, "pack", "verify"))
    parser.add_argument("--root", type=Path, default=p.j.ROOT)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--checkpoints", type=Path, default=p.backbone.CHECKPOINTS)
    parser.add_argument("--guard-service", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    args = parser.parse_args()
    if args.mode in p.STAGES:
        p.predict(
            args.root,
            args.mode,
            args.checkpoints,
            args.fit,
            guard=args.guard_service,
            reserve=args.reserve_gb,
        )
        return
    pin, stats = p.publish(
        args.root, args.fit, verify=args.mode == "verify", reserve=args.reserve_gb
    )
    p.locked(pin)
    print(pin, stats["submitted"], stats["scores"], flush=True)


if __name__ == "__main__":
    main()
