"""Recompute the complete paired test with no model or new simulations."""

import argparse

from nanollm.rival import league
from nanollm.workshop import two_drives as study
from nanollm.workshop import two_results as results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sha256", required=True, help="Published selection digest")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    report = results.measure(study.ROOT, a.sha256)
    league.ensure(results.REPORT, report, verify=a.verify)
    print(report["primary"])


if __name__ == "__main__":
    main()
