"""Certify linear torque-sharing limits against both measured response matrices."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import rim_bounds as api
from atompile.fetch import digest
from nanollm.workshop import shared_load as data
from nanollm.workshop.body_cuts import encode

PLAN = "eb8e2019bef4780cac8a7c78d81fe942179080fdfd345e606d6aac237c0ac987"
REPORT = Path("reports/shared-load-bounds.json")


def compute():
    plan = data.check(PLAN)
    rows = {name: api.limits(entry) for name, entry in plan["drawings"].items()}
    return dict(
        version="rim-bounds-1",
        plan=PLAN,
        rules=digest(Path(api.__file__)),
        reference_pN_nm=1000,
        band_mdeg=[20, 40],
        gears=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--record", action="store_true")
    action.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.record and REPORT.exists():
        parser.error("Use a fresh location")
    data.write_once(REPORT, encode(compute()), args.verify)
    print(digest(REPORT))


if __name__ == "__main__":
    main()
