"""File a calibration check on public margins, then verify the original scores before comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atompile import tooth_grades as t
from atompile import tooth_thresholds as h
from atompile.fetch import digest
from nanollm.workshop.indexed_fields import write_once

PIN = "5fce4f7b52c414371494e934fda3c840db301d0ffbfb782febe3402c1756a8e9"
CFG = Path("configs/tooth-thresholds.json")
PICKS = Path("reports/tooth-thresholds.json")
RESULT = Path("reports/tooth-threshold-grades.json")


def setup():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Different threshold protocol")
    cfg = json.loads(CFG.read_bytes())
    src = cfg["sources"]
    if (
        cfg["version"] != "tooth-thresholds-1"
        or tuple(cfg["players"]) != h.MODELS
        or tuple(cfg["support"]) != h.f.SUPPORT
        or tuple(cfg["modes"]) != h.f.MODES
        or cfg["held"] != len(h.HELD)
        or cfg["groups"] != len(h.f.PANELS)
        or any(Path(name).is_symlink() or digest(Path(name)) != sha for name, sha in src.items())
    ):
        raise ValueError("Changed forecast protocol")
    forecasts = t.locked(src[str(t.READOUT)])
    if forecasts["job"]["plan"] != src[str(t.experiment.PLAN)]:
        raise ValueError("Changed questions")
    earlier = t.examples()
    answers = h.answers(forecasts, earlier)
    return dict(
        version=cfg["version"],
        protocol=PIN,
        history=earlier,
        forecasts=src[str(t.READOUT)],
        method=digest(Path(h.__file__)),
        script=digest(Path(__file__)),
        answers=answers,
    ), forecasts


def grade(picks, forecast, key, reference):
    if t.d.encode(picks) != t.d.encode(t.d.read(PICKS, key)):
        raise ValueError("Different choices from earlier examples")
    official = t.d.read(t.RESULT, reference)
    if official["forecasts"] != picks["forecasts"] or official["plan"] != forecast["job"]["plan"]:
        raise ValueError("Different questions or forecasts")
    plan = t.d.read(t.experiment.PLAN, official["plan"])
    experiment = t.d.read(t.experiment.OUT, official["result"])
    records = t.d.read(t.experiment.RAW, experiment["archive"], 22_000_000, packed=True)
    if t.d.stamp(records) != experiment["payload"] or experiment["plan"] != official["plan"]:
        raise ValueError("Different launches")
    prior = h.f.evaluate(plan, records, forecast)
    if any(t.d.encode(official[k]) != t.d.encode(v) for k, v in prior.items()):
        raise ValueError("Earlier result failed replay")
    y, _ = h.f.decisions(plan, records)
    scores = h.evaluate(y, forecast, picks["answers"])
    for mode in h.f.MODES:
        for name, groups in scores["groups"][mode].items():
            if groups["held"]["original"] != prior["players"][mode][name]["held"]:
                raise ValueError("Different original performance")
    return dict(
        version="tooth-threshold-grades-1",
        protocol=PIN,
        picks=key,
        official=reference,
        reference=prior["reference"],
        **scores,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("record", "verify", "grade", "check"))
    p.add_argument("--choices")
    p.add_argument("--reference")
    args = p.parse_args()
    compare = args.phase in ("grade", "check")
    verify = args.phase in ("verify", "check")
    if not all(bool(a) == compare for a in (args.choices, args.reference)):
        p.error("Supply --choices and --reference only for grade and check")
    path = RESULT if compare else PICKS
    if path.is_symlink() or path.exists() != verify:
        p.error("Use an existing file for verify and check, or a fresh path to record and grade")
    answers, report = setup()
    doc = grade(answers, report, args.choices, args.reference) if compare else answers
    write_once(path, t.d.encode(doc), verify)
    print(
        path,
        digest(path),
        doc["primary"] if compare else answers["answers"]["examples"]["league"]["calls"],
    )


if __name__ == "__main__":
    main()
