"""Repeat all displaced idler installations at two smaller time steps."""

import argparse
from dataclasses import asdict
from pathlib import Path

import idler_margin as margin
import numpy as np

from atompile.fetch import digest
from nanollm.transmission import dynamics as dyn
from nanollm.transmission import export, play

BASE = Path("reports/idler-margin.json")
STEPS = (0.005, 0.0025, 0.002)


def compare(cases):
    summary = []
    for name, records in cases.items():
        if tuple(r["dt_ps"] for r in records) != STEPS:
            raise ValueError("Incomplete step comparison")
        rows = [r["result"] for r in records]
        peaks = [m.get("peak_reaction_nn") for m in rows]
        delivered = [m.get("delivery_fraction") for m in rows]
        ok = [m["admissible"] for m in rows]
        summary.append(
            dict(
                installation=name,
                passed=ok,
                stable_decision=all(v == ok[0] for v in ok),
                finer_decisions_match=ok[1] == ok[2],
                peak_nn=peaks,
                delivery=delivered,
            )
        )
    return dict(
        results=summary,
        passes=[sum(r["passed"][i] for r in summary) for i in range(3)],
        consistent=sum(r["stable_decision"] for r in summary),
        finer_agree=sum(r["finer_decisions_match"] for r in summary),
        all_pass=sum(all(r["passed"]) for r in summary),
    )


def run(root, report, verify):
    parent = play.load(BASE)
    old = parent["recipe"]
    program, origin = export.select(margin.PARENT, "model_play")
    native = [digest(dyn.LIBRARY), digest(play.parts.LIBRARY)]
    if (
        old["parent"] != origin
        or old["program"] != list(program)
        or old["script"] != digest(Path(margin.__file__))
        or old["native"] != native
    ):
        raise ValueError("Idler sensitivity protocol changed")
    recipe = dict(parent=digest(BASE), steps=list(STEPS), script=digest(Path(__file__)))
    play.checked(root / "protocol.json", recipe, not verify)
    domain = dyn.Domain()
    runs = {}
    combined = {}
    for name, duty, _ in margin.panel():
        if not name.endswith(("_plus", "_minus")):
            continue
        prior = parent["runs"][name]
        if prior["dt_ps"] != STEPS[0] or prior["duty"] != asdict(duty):
            raise ValueError("Unmatched 5 fs displacement")
        combined[name] = [prior]
        for step, tag in zip(STEPS[1:], ("half", "two"), strict=True):
            location = root / name / tag
            if not verify and not location.exists():
                export.build(domain, location, program, duty, dt=step, pitches=64, origin=origin)
            train, _, trace, doc = export.verify(domain, location)
            if (
                train.program != program
                or train.duty != duty
                or doc["origin"] != origin
                or doc["protocol"] != dict(dt=step, pitches=64)
            ):
                raise ValueError("Different idler test")
            result = doc["simulation"]
            peaks = margin.peaks(train, trace)
            if peaks and np.max(peaks) != result["peak_reaction_nn"]:
                raise ValueError("Missing peak")
            row = dict(
                sha256=digest(location / "transmission.json"),
                duty=asdict(duty),
                dt_ps=step,
                peaks_by_turn_nn=peaks,
                result=result,
            )
            runs[name + "/" + tag] = row
            combined[name].append(row)
            print(
                name,
                tag,
                result["status"],
                result["admissible"],
                result.get("peak_reaction_nn"),
                flush=True,
            )
            del trace
    if len(runs) != 16:
        raise ValueError("Missing displacement")
    summary = compare(combined)
    play.checked(report, dict(recipe=recipe, runs=runs, summary=summary), not verify)
    print(summary["passes"], summary["consistent"], summary["finer_agree"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/idler-steps"))
    p.add_argument("--report", type=Path, default=Path("reports/idler-steps.json"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.root, args.report, args.verify)
