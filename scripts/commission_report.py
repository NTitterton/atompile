"""Convert and audit all choices, including step tests, cold starts and league history."""

import argparse

from atompile import commission
from nanollm.gears.tournament import save

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.verify:
        report = commission.check(commission.ROOT, external=commission.REPORT)
    else:
        report = commission.build()
        save(commission.REPORT, report)
    print(report["choice"])
    for name, arm in report["by_mode"]["warm"]["policies"].items():
        print(name, arm["passes"], arm["mean_credit"])
    print(report["primary"])
