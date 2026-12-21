"""Collect the tools used for calibration before unsealing the long test."""

import argparse

from nanollm.transmission.commission import collect

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    collect(workers=args.workers, verify_only=args.verify, test=args.test, limit=args.limit)
