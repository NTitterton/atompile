"""Measure a second, angle-only observation of the 24 original thermal starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import torque_reading as t
from atompile.fetch import digest

PATH = Path("configs/torque-reading.json")
OUT = Path("reports/torque-reading.json")
ORIGINAL = Path("reports/warm-rim.json")


def inputs():
    if PATH.is_symlink() or digest(PATH) != t.RULES:
        raise ValueError("Different comparison procedure")
    rules = json.loads(PATH.read_bytes())
    if any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in rules["inputs"].items()):
        raise ValueError("Changed thermal plan or reader")
    cfg = json.loads(Path("configs/warm-rim.json").read_bytes())
    plan = json.loads(Path("reports/warm-rim-plan.json").read_bytes())
    if (rules["period_fs"], *rules["checks_fs"]) != t.PERIODS:
        raise ValueError("Unexpected trial periods")
    return rules, cfg, plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["record", "verify", "table", "inventory"])
    cli.add_argument("--original")
    cli.add_argument("--tables", type=Path)
    cli.add_argument("--manifest")
    args = cli.parse_args()
    rules, cfg, plan = inputs()
    if args.stage == "inventory":
        if any(len(t.basis(period)) != 151 for period in (*t.PERIODS, None)):
            raise ValueError("Unexpected observer")
        print(t.RULES, len(plan["cases"]), list(t.METHODS))
        return
    if ORIGINAL.is_symlink() or not args.original or digest(ORIGINAL) != args.original:
        raise ValueError("Need the published thermal report")
    grade = json.loads(ORIGINAL.read_bytes())
    if grade["plan"] != rules["inputs"]["reports/warm-rim-plan.json"]:
        raise ValueError("Wrong preparation list")
    if args.stage == "table":
        from atompile import rim_signals

        if not args.tables or not args.manifest:
            cli.error("Supply the Rim Signals folder and trusted digest")
        db = rim_signals.evidence(args.tables, sha256=args.manifest)
        source = rim_signals.motions(db)
        if source[:2] != (cfg, plan):
            raise ValueError("Different thermal observation plan")
    else:
        if args.tables or args.manifest:
            cli.error("Choose table to read Rim Signals")
        cases = t.origin.load_cases(Path("reports/warm-rim-samples.jsonl.gz"), grade["samples"])
        source = cfg, plan, cases
    result = dict(
        protocol=t.RULES,
        thermal=args.original,
        observer=digest(Path(t.__file__)),
        **t.report(source, grade),
    )
    data = (
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    )
    if OUT.is_symlink():
        raise ValueError("Expected private output")
    if args.stage == "record":
        with OUT.open("xb") as f:
            f.write(data)
    elif OUT.read_bytes() != data:
        raise ValueError("Different observation or predictions")
    print(OUT, digest(OUT), result["primary"][t.PRIMARY])


if __name__ == "__main__":
    main()
