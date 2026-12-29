"""Recover proposals, integer cost checks and statistics without the two-phase tables."""

import argparse

from nanollm.workshop import combination_report as study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    receipt = study.check(args.result)
    print("checked", receipt["rows"], receipt["payload"])


if __name__ == "__main__":
    main()
