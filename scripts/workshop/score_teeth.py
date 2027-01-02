"""Verify the locked masks and regrade the designer transfer comparison offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from atompile import tooth_forecasts as f
from atompile import tooth_grades as t
from atompile.fetch import digest
from nanollm.workshop.indexed_fields import write_once


def grade(forecasts, result):
    report = t.locked(forecasts)
    trials = t.experiment
    summary = t.d.read(trials.OUT, result)
    pin = summary["plan"]
    if (
        pin != report["job"]["plan"]
        or summary["protocol"] != trials.PIN
        or summary["recorded"] != 3072
        or summary["repeated"] != 3072
    ):
        raise ValueError("The answer sheets and measurements differ")
    plan = t.d.read(trials.PLAN, pin)
    trials.names(plan)
    records = t.d.read(trials.RAW, summary["archive"], 22_000_000, packed=True)
    if summary["payload"] != t.d.stamp(records):
        raise ValueError("Changed launch collection")
    observed = {
        (w, row["key"][0], row["key"][2]): row["ok"]
        for w, block in records.items()
        for row in block
    }
    if any(summary[k] != v for k, v in trials.score(plan, observed).items()):
        raise ValueError("Wrong earlier grades")
    scores = f.evaluate(plan, records, report)
    for key in f.PLAYERS:
        for mode in f.MODES:
            values = f.assigned(key, mode, report)
            if f.decode(f.encode(values)) != values:
                raise ValueError("The response format changed")
    return dict(
        version="tooth-grades-1",
        rules=t.PIN,
        implementation=digest(Path(f.__file__)),
        script=digest(Path(__file__)),
        plan=pin,
        forecasts=forecasts,
        result=result,
        **scores,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("record", "verify"))
    parser.add_argument("--forecasts", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    verify = args.phase == "verify"
    if t.RESULT.is_symlink() or t.RESULT.exists() != verify:
        parser.error("Use record for a fresh output or verify for an existing report")
    doc = grade(args.forecasts, args.result)
    write_once(t.RESULT, t.d.encode(doc), verify)
    print(t.RESULT, digest(t.RESULT), doc["primary"], flush=True)


if __name__ == "__main__":
    main()
