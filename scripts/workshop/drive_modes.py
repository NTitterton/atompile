"""Recover the by-motor decomposition of Five Brake Design without generating decisions."""

import argparse

from atompile import drive_modes as mode
from atompile.fetch import digest
from nanollm.workshop.five_loads import budget
from nanollm.workshop.indexed_fields import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["practice", "test"])
    parser.add_argument(
        "--record", action="store_true", help="Write fresh output instead of verifying it"
    )
    parser.add_argument("--results")
    parser.add_argument("--refinement")
    parser.add_argument("--reserve-gb", type=float, default=10.0)
    args = parser.parse_args()
    test = args.phase == "test"
    if test != (args.results is not None) or test != (args.refinement is not None):
        parser.error("Provide both digests for test and neither for practice")
    target = mode.RESULT if test else mode.PRACTICE
    if target.is_symlink() or target.exists() == args.record:
        raise ValueError("Record on a fresh path or verify the existing report")
    report = mode.describe(args.results, args.refinement) if test else mode.training()
    raw = mode.d.encode(report)
    if len(raw) > mode.d.LIMIT:
        raise ValueError("Oversized drive results")
    if args.record:
        budget(target.parent, args.reserve_gb, mode.d.LIMIT)
    write_once(target, raw, not args.record)
    sha = digest(target)
    mode.d.read(target, sha)
    print(target, sha)
    for name in (*mode.MOTORS, "all"):
        if test:
            print(
                name,
                *(
                    report["fields"][k][name]["against"]["supervised"]["change"]
                    for k in mode.FIELDS
                ),
            )
        else:
            print(name, report["groups"][name]["robust"], report["groups"][name]["variable_within"])


if __name__ == "__main__":
    main()
