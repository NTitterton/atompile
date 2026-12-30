"""Lock all ten nominations for the transfer experiment before fresh load tests."""

import argparse
from pathlib import Path

from nanollm.workshop import trim_policies as policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*policy.p.STAGES, "record", "verify", "check"))
    parser.add_argument("--models", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--plan")
    parser.add_argument("--seal")
    parser.add_argument("--reserve-gb", type=float, default=12)
    args = parser.parse_args()
    if args.mode == "check":
        if not args.seal:
            parser.error("Supply --seal")
        _, outcome = policy.locked(args.seal)
        print(args.seal, {k: v["moves"] for k, v in outcome["choices"].items()})
        return
    if not args.root or args.root.is_symlink() or not args.plan or not args.checkpoints:
        parser.error("Need --root, --checkpoints and --plan")
    if args.mode in policy.p.STAGES:
        if not args.models:
            parser.error("Specify --models")
        policy.predict(
            args.plan,
            args.mode,
            args.checkpoints,
            args.models,
            args.root / args.mode,
            args.reserve_gb,
        )
        return
    policy.publish(
        args.plan,
        args.root / "first",
        args.root / "repeat",
        args.reserve_gb,
        args.mode == "verify",
        args.checkpoints,
    )
    pin = policy.t.digest(policy.t.PICKS)
    _, outcome = policy.locked(pin)
    print(args.mode, pin, len(outcome["policies"]["labels"]), flush=True)


if __name__ == "__main__":
    main()
