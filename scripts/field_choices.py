"""Freeze all choices using the physical prompts and static contacts, ahead of full-cycle scoring."""

from __future__ import annotations

import argparse
from copy import copy
from pathlib import Path

import coordinate_choices as baseline
import cycle_trials as tables
import field_fit as weights
import numpy as np

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

base = weights.base
panel = weights.panel
ORIGINAL = ("spatial", "geometry")
CODES = np.array(ta.CODES)


def control(a):
    b = copy(a)
    b.out = a.control
    return b


def names():
    cfg = weights.settings()
    groups = [f"{v}.{s}" for v in (*cfg["variants"], *ORIGINAL) for s in cfg["steps"]]
    return [k for g in groups for k in [*(f"{g}.{n}" for n in cfg["seeds"]), g]]


def distributions(a, role, records, comparators):
    if role not in ("test", "validation"):
        raise ValueError("Only predict evaluation cases")
    cfg = weights.settings()
    native = base.checks.settings()
    fields = weights.source.check(weights.source.DEST, a.reports / weights.source.REPORT.name)
    predictions = {}
    expected = None
    for key in (*cfg["variants"], *ORIGINAL):
        if key in ORIGINAL:
            ids, data = base.inputs(control(a), key, role)
        else:
            rows, data = weights.inputs(a, role, key, fields)
            ids = [r["id"] for r in rows]
        if expected is None:
            expected = ids
            cases = rows
        if expected != ids:
            raise ValueError("Changed evaluation order")
        for step in cfg["steps"]:
            label = f"{key}.{step}"
            probs = []
            for seed in cfg["seeds"]:
                name = f"{label}.{seed}"
                model = (
                    base.restored(a.control, comparators[name], native)
                    if key in ORIGINAL
                    else weights.restore(a, records[name], cfg)
                )
                p = model.forecast(data).exp().numpy().astype(np.float64)
                predictions[name] = p
                probs.append(p)
            predictions[label] = np.mean(probs, axis=0)
    if list(predictions) != names():
        raise ValueError("Missing field policy")
    return cases, predictions


def decisions(rows, p):
    if any(len(v) != len(rows) for v in p.values()):
        raise ValueError("Wrong number of predictions")
    chosen = {k: baseline.preferred(v) for k, v in p.items()}
    take = np.flatnonzero([r["cohort"] == "reserved" for r in rows])
    if not len(take):
        return chosen, None
    seven = dj.questions()
    if [rows[i] for i in take] != [{k: v for k, v in r.items() if k != "codes"} for r in seven]:
        raise ValueError("Mismatched seven-option panel")
    allowed = dj.mask(seven)
    restricted = {k: dj.select(v[take], allowed) for k, v in p.items()}
    return chosen, as_rows(seven, "disjoint", restricted)


def as_rows(rows, role, chosen):
    return [
        dict(id=r["id"], role=role, **{k: ta.CODES[int(v[i])] for k, v in chosen.items()})
        for i, r in enumerate(rows)
    ]


def match_control(a, records):
    doc = panel.read(a.reports / f"coordinates-{a.stage}.json")
    if (
        doc["stage"] != a.stage
        or doc["protocol"] != digest(base.checks.CONFIG)
        or doc["script"] != digest(Path(baseline.__file__))
        or doc["training"] != digest(base.receipt(control(a)))
    ):
        raise ValueError("Different comparator")
    text = tables.read(a.reports / f"coordinates-{a.stage}-choices.csv.gz", doc["choices"])
    keys = ["id", "role", *(k for k in names() if k.startswith(("spatial.", "geometry.")))]
    for old, new in zip(tables.rows(text), records, strict=True):
        if any(old[k] != new[k] for k in keys):
            raise ValueError("Changed baseline choices")


def freeze(a):
    trained = weights.verify(a)
    controls = base.verify(control(a))
    out = []
    report = {}
    for role in ("validation", "test"):
        rows, p = distributions(a, role, trained, controls)
        chosen, limited = decisions(rows, p)
        report[role] = dict(requests=len(rows), order=fingerprint([r["id"] for r in rows]))
        out.extend(as_rows(rows, role, chosen))
        if role == "validation":
            if limited is not None:
                raise ValueError("Wrong validation panel")
            validation = baseline.score(a, rows, chosen)
    if limited is None or len(limited) != 336:
        raise ValueError("Missing secondary panel")
    match_control(a, out)
    out.extend(limited)
    report["disjoint"] = dict(requests=len(limited), order=fingerprint([r["id"] for r in limited]))
    filename = a.dest / f"field-{a.stage}"
    saved = tables.save(filename.with_name(filename.name + "-choices.csv.gz"), tables.csv_text(out))
    receipt = dict(
        script=digest(Path(__file__)),
        contact=weights.source.PIN,
        stage=a.stage,
        training=digest(weights.receipt(a)),
        comparator=digest(a.reports / f"coordinates-{a.stage}.json"),
        menu=dj.PIN,
        choices=saved,
        roles=report,
        policies=names(),
        validation=validation,
    )
    panel.source.write_once(filename.with_suffix(".json"), receipt)
    for key, r in validation["all"].items():
        if key.count(".") == 1:
            print(key, r["mean"], r["perfect"], r["distinct"])
    print(len(out), len(names()), len(out) * len(names()), saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    weights.options(p)
    p.add_argument("--control", type=Path, default=base.ROOT)
    p.add_argument("--dest", type=Path, default=base.fit.REPORTS)
    args = p.parse_args()
    base.fit.prepare()
    freeze(args)
