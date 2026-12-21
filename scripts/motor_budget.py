"""Seal the existing compose choices, run the new motor duties and check the results."""

import argparse

from nanollm.gears.tournament import save
from nanollm.library import motor_budget as study


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "cycles", "report", "check"))
    p.add_argument(
        "--workers",
        type=int,
        choices=range(1, 13),
        help="Generate missing simulations. Omit to verify existing measurements.",
    )
    args = p.parse_args()
    if args.workers and args.stage in ("report", "check"):
        p.error("Report and check only read existing measurements")
    mode = "check" if args.stage == "report" else args.stage
    data = study.collect(mode, workers=args.workers or 0)
    print(data["totals"])
    print("Locked choices", data["seal"])
    if mode == "check":
        from nanollm.library import motor_budget_report

        result = motor_budget_report.summarize(data)
        if args.stage == "report":
            save(study.REPORT, result)
        if not motor_budget_report.same(study.read(study.REPORT), result):
            raise ValueError("Summary differs from independent reconstruction")
        print(result["primary"])


if __name__ == "__main__":
    main()
