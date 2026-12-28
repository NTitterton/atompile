"""Optimize and test a fixed gear pair under both supported input drives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import two_drives as d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=d.STAGES + d.PANELS)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Replay saved assignments and check every scalar without simulating",
    )
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 13))
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--sha256", help="Published selection SHA-256 for all three final panels")
    args = parser.parse_args()
    if bool(args.sha256) != (args.stage in d.PANELS):
        parser.error("--sha256 is required only for test, refine and endurance")
    with nullcontext(None) if args.verify else ThreadPoolExecutor(args.workers) as pool:
        kwargs = dict(pool=pool, reserve=args.reserve_gb)
        if args.stage in d.STAGES:
            report = d.search(d.ROOT, through=args.stage, **kwargs)
            if report is not None:
                league.ensure(d.SEAL, report, verify=args.verify)
                print(d.SEAL, digest(d.SEAL))
        else:
            stamp = d.evaluate(d.ROOT, args.stage, args.sha256, **kwargs)
            print(args.stage, stamp["receipts"], stamp["launches"], stamp["steps"])
        print("Checked through" if args.verify else "Complete through", args.stage)


if __name__ == "__main__":
    main()
