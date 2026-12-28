"""Simulate and audit the four independent or repeated Shims panels."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import shims


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("plan", *shims.PANELS))
    p.add_argument("--workers", type=int, default=2, choices=range(1, 17))
    p.add_argument("--reserve-gb", type=float, default=10)
    p.add_argument("--sha256", help="Published Shims decision file hash for every held-out panel")
    p.add_argument(
        "--stop", type=int, help="Stop at this many installations, including existing receipts"
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild scores and assignments from saved measurements",
    )
    args = p.parse_args()
    if args.panel == "plan":
        print(json.dumps({k: shims.schedule(k) for k in shims.PANELS}, indent=2))
        return
    with nullcontext(None) if args.verify else ThreadPoolExecutor(args.workers) as pool:
        receipt, _ = shims.run(
            shims.ROOT,
            args.panel,
            pool=pool,
            reserve=args.reserve_gb,
            sha256=args.sha256,
            stop=args.stop,
        )
    if args.panel == "train" and receipt["count"] == receipt["schedule"]["count"]:
        league.ensure(shims.TRAIN, receipt, verify=args.verify)
        print(shims.TRAIN, digest(shims.TRAIN))
    print(args.panel, receipt["receipts"], receipt["launches"], receipt["steps"])


if __name__ == "__main__":
    main()
