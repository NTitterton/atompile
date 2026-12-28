"""Check the recorded inputs and compare the training resolutions."""

import argparse

from atompile.fetch import digest
from nanollm.rival import league
from nanollm.workshop import mounting_repeats as study
from nanollm.workshop.repeat_report import collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    report, *_ = collect()
    league.ensure(study.REPORT, report, verify=args.verify)
    print(study.REPORT, digest(study.REPORT), report["primary"])


if __name__ == "__main__":
    main()
