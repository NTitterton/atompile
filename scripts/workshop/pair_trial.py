"""Audit all 1,024 training requests with one additional two-tooth trial."""

import argparse
from pathlib import Path

from nanollm.workshop import cache
from nanollm.workshop import pair_trial_inputs as data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--verify", action="store_true")
    flags.add_argument("--record", action="store_true")
    parser.add_argument("--reserve-gb", type=float, default=10)
    parser.add_argument("--report-reserve-gb", type=float, default=10)
    args = parser.parse_args()
    cache.budget(args.output.parent, args.reserve_gb, data.SIZE)
    cache.budget(data.TRAIN.parent, args.report_reserve_gb, 1_000_000)
    report = data.labels(args.root, args.output, args.verify)
    data.b.sweep.record(data.TRAIN, report, args.verify)
    pin = data.digest(data.TRAIN)
    data.training(args.output, pin)
    print(data.TRAIN, pin, flush=True)


if __name__ == "__main__":
    main()
