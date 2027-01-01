"""Apply the registered five-brake contact comparison to complete, measured rims."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from . import brake_finals as pair
from . import eight_results as results

d, e, loads = pair.d, results.e, pair.loads
OUT = Path("reports/eight-finals.json")
TAPE = d.archive(OUT)
LIMIT = pair.LIMIT


def roster(doc):
    names = doc["direct"]
    if (
        set(doc["nominations"]) != set(results.ENGINEERING)
        or sorted({item["wheel"] for item in doc["nominations"].values() if item is not None})
        != names
    ):
        raise ValueError("Unexpected final entries")
    for arm, item in doc["nominations"].items():
        if item is None:
            if doc["terminal"][arm]["invalid"] != e.N:
                raise ValueError("Missing a balanced submission")
        else:
            d.s.number(item["wheel"])
            indices = item["indices"]
            if (
                not indices
                or indices != sorted(set(indices))
                or any(type(i) is not int or not 0 <= i < e.N for i in indices)
                or not 1 <= item["candidates"] <= e.N
                or any(item["result"] != doc["individual"]["fine"][arm][i] for i in indices)
            ):
                raise ValueError("Invalid selected terminal entry")
    return names


def keys(names):
    if not 0 <= len(names) <= 2 or names != sorted(set(names)):
        raise ValueError("Expected at most two different whole rims")
    for w in names:
        d.s.number(w)
    return [
        (step, j, w, i) for j, w, i, step in product(range(16), names, loads.STEPS, loads.PANELS)
    ]


def join(drawings, rows, spec):
    names = sorted(drawings)
    bands = {w: [{p: {} for p in loads.PANELS} for _ in loads.STEPS] for w in names}
    for w, v in drawings.items():
        if v["name"] != w or v["mass_mDa"] != loads.MASS or not v["moment_Da_A2"] > 0:
            raise ValueError("Changed mass, moment or drawing name")
    for key, row in zip(keys(names), rows, strict=True):
        if row["key"] != list(key):
            raise ValueError("Missing, repeated or reordered start group")
        step, _, w, i = key
        opening = loads.decode(row, drawings[w]["moment_Da_A2"], spec)
        bands[w][i][step].update(opening)
    for band in bands.values():
        loads.robust(band)
    return bands


def grade(reference, bands, doc):
    if sorted(bands) != roster(doc):
        raise ValueError("Different nominees or missing measurements")
    control = pair.outcomes(reference)
    if control["robust"] != 81 or control["labels"]["nominal"] != 111:
        raise ValueError("Changed direct control")
    profiles = {w: pair.outcomes(b) for w, b in bands.items()}
    if d.REFERENCE in profiles and profiles[d.REFERENCE] != control:
        raise ValueError("Different results for repeating control")
    evaluation = {}
    for arm, item in doc["nominations"].items():
        if item is None:
            evaluation[arm] = None
            continue
        w = item["wheel"]
        index = item["indices"][0]
        prediction = dict(
            **item["result"], coarse=doc["individual"]["coarse"][arm][index]["robust"]
        )
        evaluation[arm] = pair.assess(w, reference, bands[w], control, profiles[w], prediction)
    return dict(
        evaluation=evaluation,
        profiles=profiles,
        reference=d.REFERENCE,
        control_profile=control,
        joint={a: bool(x and x["joint"]["both"]) for a, x in evaluation.items()},
    )
