"""Lock predictions before testing the 8-tooth driver and the 32-tooth output."""

import argparse
from pathlib import Path

from nanollm.transmission import reducer, reducer_policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["observations", "predict", "sealed", "test", "verify", "report", "check"]
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--models", type=Path, default=Path("artifacts/models"))
    p.add_argument("--motor-path", type=Path, default=Path("artifacts/alternatives/nanollm-motor"))
    p.add_argument("--root", type=Path, default=reducer.ROOT)
    p.add_argument("--limit", type=int, help="Stop after this many four-condition blocks")
    p.add_argument("--export", type=Path, default=Path("artifacts/atompile/reducer"))
    args = p.parse_args()
    if args.limit and args.mode != "test":
        p.error("Only test accepts --limit")
    if args.mode == "observations":
        reducer.observations(args.root, args.workers)
        reducer.check_observations(args.root, native=True)
    elif args.mode == "predict":
        reducer_policy.predict(args.root, args.models, args.motor_path)
    elif args.mode == "sealed":
        _, lock = reducer_policy.sealed(args.root)
        print("Verified", reducer.fingerprint(lock))
    elif args.mode in ("test", "verify"):
        reducer_policy.evaluate(
            args.root, args.workers, verify=args.mode == "verify", limit=args.limit
        )
    else:
        from atompile import reducer as release

        if args.mode == "report":
            release.export(args.root, args.export)
        report = release.check(args.export, external=release.REPORT)
        print(report["primary"])


if __name__ == "__main__":
    main()
