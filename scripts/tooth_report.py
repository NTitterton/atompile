"""Report preselected search arms and paired controls without choosing again on test."""

import argparse
from pathlib import Path

from atompile.fetch import atomic_json
from atompile.tooth import read
from nanollm.gears.tooth_report import check, export, summarize

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/tooth"))
    p.add_argument("--config", type=Path, default=Path("configs/tooth.json"))
    p.add_argument("--report", type=Path, default=Path("reports/teeth.json"))
    p.add_argument("--exports", nargs="+")
    p.add_argument("--dest", type=Path, default=Path("artifacts/examples/tooth"))
    args = p.parse_args()
    cfg = read(args.config)
    arena, result = check(args.root, cfg)
    report = summarize(args.root, cfg, arena, result)
    atomic_json(args.report, report)
    for key, r in report["results"].items():
        values = r["objective"]
        print(
            key,
            r["program"],
            values["admissible"],
            values["completed"],
            round(values["utility"], 4),
        )
    for key in args.exports or []:
        if key not in result["results"]:
            raise ValueError("Unexpected arm")
        item = export(args.root, args.dest, key, arena, result)
        print("Saved nominal replay", key, item["simulation"]["status"])
