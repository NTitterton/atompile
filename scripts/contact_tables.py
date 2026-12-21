"""Audit force signs, finite differences and capped geometry before dataset inclusion."""

import argparse
from pathlib import Path

from atompile.contact import build
from atompile.fetch import atomic_json

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--dest", type=Path, default=Path("artifacts/atompile/contacts"))
    p.add_argument("--report", type=Path, default=Path("reports/contacts.json"))
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument(
        "--pbe-shells",
        choices=(2, 3),
        type=int,
        default=3,
        help="Require 30 and 57 atoms (2), or also 115 (3). Only omit a whole incomplete shell.",
    )
    p.add_argument(
        "--profiles", action="store_true", help="Require independent PBE displacement profiles"
    )
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    if a.pilot and (a.dest == p.get_default("dest") or a.report == p.get_default("report")):
        p.error("Use separate paths for a partial study")
    report = build(
        a.root, a.dest, pilot=a.pilot, extra=a.extra, profiles=a.profiles, pbe_shells=a.pbe_shells
    )
    atomic_json(a.report, report)
    for k, table in report["files"].items():
        print(k, table["rows"], "rows")
    for name, group in report["results"].items():
        if group:
            print(
                name,
                round(max(v["net_force_ev_a"] for v in group.values()), 8),
                {k: round(v["projected_ev_a"], 4) for k, v in group.items() if "-2-" in k},
            )
