"""Reproduce the registered program and mounting choices from inputs and weights alone."""

from __future__ import annotations

import argparse
from pathlib import Path

import joint_fit as fit
import joint_launch as lab
import joint_records as rec
import numpy as np

from atompile.fetch import digest
from nanollm.gears import joint
from nanollm.gears import joint_agent as ag
from nanollm.gears import joint_motion as jm
from nanollm.gears import joint_trials as trial
from nanollm.gears.tournament import fingerprint

REPORT = Path("reports/joint-agent.json")


def run():
    data = fit.Designs.read()
    reference = rec.load(lab.FIT)
    lock = rec.load(lab.LOCK)
    lab.selections(data.rows, data.study)
    held = {r["id"]: r for r in lock["rows"]}
    if len(held) != 112 or set(held) != {data.rows[i]["id"] for i in data.indices["test"]}:
        raise ValueError("Changed committed requests")
    totals = {}
    for name, ids in joint.LIBRARIES.items():
        model = ag.Agent.open(library=name)
        if model.model_sha != reference["models"][name]["sha256"]:
            raise ValueError("Unregistered player weights")
        if model.table_sha != rec.load(lab.forecast.FORECAST)["sha256"]:
            raise ValueError("Changed table")
        expected = fit.choices(data.features, model.model, reference["models"][name]["fixed"])
        choices = []
        for j, row in enumerate(data.rows):
            doc = model.decisions(index=j + 1)
            booked = data.book[j]
            if (
                doc["id"] != row["id"]
                or doc["prompt"] != row["prompt"]
                or doc["details"] != row["details"]
            ):
                raise ValueError("Different request")
            menu = doc["menu"]
            if [x["program"] for x in menu] != list(ids) or [x["code"] for x in menu] != [
                booked["codes"][i] for i in ids
            ]:
                raise ValueError(f"Different candidate positions on {name} request {j + 1}")
            for p, v in expected.items():
                m = int(v[j])
                selected = ag.selection(doc, p)
                if m != selected["program"] or booked["codes"][m] != selected["code"]:
                    raise ValueError(f"Different {p} decision on {name} request {j + 1}")
                if row["id"] in held and held[row["id"]][name][p] != m:
                    raise ValueError("Different test choice")
            for role, k in (
                ("search", 1 + list(joint.LIBRARIES).index(name)),
                ("search_intact", 0),
            ):
                m, c = booked["best"][k]
                if doc["selected"][role] != dict(program=m, code=c):
                    raise ValueError("Different search baseline")
            for label, r in doc["stress"].items():
                if tuple(r) != jm.ta.CASES or not np.isclose(sum(r.values()), 1):
                    raise ValueError("Invalid stress distribution")
                expected_p = model.model.predict(data.features.take([j]), policy=label)[0]
                if not np.allclose(list(r.values()), expected_p, rtol=0.0, atol=1e-10):
                    raise ValueError("Different tester")
            choices.append(doc["selected"])
            if (j + 1) % 40 == 0:
                print(name, j + 1, flush=True)
        totals[name] = dict(
            requests=len(choices),
            proposals=len(choices) * len(ids),
            programs=len(choices) * len(expected),
            locked=len(held) * len(expected),
            searches=len(choices) * 2,
            weights=model.model_sha,
            choices=fingerprint(choices),
        )
    return dict(
        script=digest(Path(__file__)),
        reader=digest(Path(ag.__file__)),
        forecasts=digest(lab.forecast.FORECAST),
        lock=digest(lab.LOCK),
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        models=totals,
        check_stages=list(trial.STAGES[:3]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = run()
    rec.ensure(REPORT, result, not a.verify)
    print(digest(REPORT))
