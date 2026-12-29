"""Solve the seven drawings of a Sectors menu with identical load sites."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import sector_inputs as inputs
from . import sectors

CONFIG = inputs.PIN
MENUS = "1f54b4e4a22b90416dc58cd20aa29c4bdc74d960e889f7f1c5734d1b96bbdc5c"
TRAIN = Path("reports/sector-train.json")
FIT = Path("reports/sector-fit.json")
CHOICES = Path("reports/sector-choices.json")
TEST = Path("reports/sector-test.json")
REPORT = Path("reports/sectors.json")
BRIEFS = {"train": TRAIN, "test": TEST}
ROOT = Path("runs/sectors")
c = inputs.c
p = inputs.p


def measurements(stage):
    return BRIEFS[stage].with_suffix(".json.gz")


def menus(stage):
    if stage not in inputs.PARTS:
        raise ValueError("Unknown panel")
    return inputs.load_menus(MENUS)[stage]


def seal(stage, expected):
    """The label computation for test rows requires a complete set of proposals."""
    if stage == "train":
        if expected != MENUS or digest(inputs.PLAN) != expected:
            raise ValueError("Need frozen menus")
    elif stage == "test":
        if not expected or not CHOICES.is_file() or digest(CHOICES) != expected:
            raise ValueError("Publish all proposals first")
        doc = json.loads(CHOICES.read_bytes())
        if (
            doc["menus"] != MENUS
            or doc["fit"] != digest(FIT)
            or doc["training"] != digest(TRAIN)
            or doc["protocol"] != CONFIG
        ):
            raise ValueError("Unexpected choices")
        n = inputs.settings()["pools"]["test"]
        for mode in ("ordered", "relabelled"):
            choices = doc[mode]["choices"]
            if len(choices) != 13 or any(
                len(v) != n
                or any(
                    type(a) is not int or not 0 <= a < (8 if k.endswith("-tester") else 6)
                    for a in v
                )
                for k, v in choices.items()
            ):
                raise ValueError("Incomplete choices")
        if len(doc["controls"]) != 5 or any(
            len(v) != n or any(type(a) is not int or not 0 <= a < 6 for a in v)
            for v in doc["controls"].values()
        ):
            raise ValueError("Incomplete controls")
    else:
        raise ValueError("Unknown panel")


def drawing(ids, stamp, pair_mDa, counts):
    driver, body = c.stock()
    if c.stamp(ids) != stamp:
        raise ValueError("Wrong drawing")
    cut = body.build(ids)
    part = cut.part
    if list(p.composition(part)) != counts or c.mass(driver.atoms) + c.mass(part.atoms) != pair_mDa:
        raise ValueError("Unequal mass or topology")
    carbons = np.flatnonzero(part.atoms.numbers == 6)
    x = part.atoms.xyz[carbons]
    r = c.radii(x)
    support = cut.retained[carbons[(r <= p.spring.INNER) | (r >= p.spring.OUTER)]]
    fixed = np.flatnonzero(
        (body.z == 6) & ((body.r <= p.spring.INNER) | (body.r >= p.spring.OUTER))
    )
    if not np.array_equal(support, fixed) or not np.array_equal(x, body.xyz[cut.retained[carbons]]):
        raise ValueError("Changed load or support sites")
    return part


def evaluate(row):
    ids = np.asarray(row["body_carbons"])
    points = []
    if len(row["options"]) != 6:
        raise ValueError("Incomplete menu")
    for o in [None, *row["options"]]:
        use = ids if o is None else inputs.edit(o).indices(ids)
        k = (row if o is None else o)["carbon_sha256"]
        part = drawing(use, k, row["pair_mDa"], row["counts"])
        q = sectors.measure(part)
        points.append(dict(carbon_sha256=k, **q))
    return dict(id=row["id"], points=points)


def validate(menu, sample):
    sources = [menu, *menu["options"]]
    pts = sample["points"]
    if (
        sample["id"] != menu["id"]
        or len(pts) != 7
        or [q["carbon_sha256"] for q in pts] != [m["carbon_sha256"] for m in sources]
    ):
        raise ValueError("Changed sample order")
    for q in pts:
        if (
            q["hub"] != pts[0]["hub"]
            or q["rim"] != pts[0]["rim"]
            or q["direct"] != menu["counts"][2]
            or q["second"] <= 0
            or q["hub"] <= 0
            or len(q["rim"]) != 16
            or min(q["rim"]) <= 0
            or sum(q["rim"][:8]) != sum(q["rim"][8:])
        ):
            raise ValueError("Different spring or rim inventory")
        checks = q["checks"]
        if (
            set(checks)
            != {
                "initial_work",
                "min_pivot",
                "equilibrium",
                "force",
                "moment",
                "reciprocity",
                "work",
            }
            or not np.all(np.isfinite(list(checks.values())))
            or checks["min_pivot"] < 1e-11
            or checks["initial_work"] < 0
            or any(
                not 0 <= v <= 1e-9
                for k, v in checks.items()
                if k not in ("initial_work", "min_pivot")
            )
        ):
            raise ValueError("Invalid linear solution")
    values = np.asarray([p["stiffness_A2"] for p in pts])
    if values.shape != (7, 16) or not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError("Bad response")
    change = (values[1:] / values[:1] - 1.0) * 1e6
    for cutoff in (500, 2000, 5000):
        if np.min(np.abs(change - cutoff)) < 0.0001:
            raise ValueError("Borderline pass decision")
    return values


def sources():
    modules = (inputs, inputs.p, inputs.p.c, sectors, sectors.spring)
    paths = [Path(m.__file__) for m in modules] + [Path(__file__)]
    return {p.name: digest(p) for p in paths}


def receipt(stage, key, rows, records):
    if len(rows) != len(records) or len(rows) != inputs.settings()["pools"][stage]:
        raise ValueError("Missing drawings")
    seen = {}
    worst = {}
    for r, s in zip(rows, records, strict=True):
        validate(r, s)
        for pt in s["points"]:
            if seen.setdefault(pt["carbon_sha256"], pt) != pt:
                raise ValueError("Inconsistent duplicate drawing")
            for k, x in pt["checks"].items():
                worst[k] = (min if k == "min_pivot" else max)(worst.get(k, x), x)
    return dict(
        version="sector-elastic-1",
        protocol=CONFIG,
        menus=MENUS,
        stage=stage,
        seal=key,
        payload=inputs.fingerprint(records),
        rows=len(rows),
        solves=7 * len(rows),
        loads=7 * 16 * len(rows),
        distinct=len(seen),
        sources=sources(),
        extremes=worst,
    )


def load(stage, rows):
    rec = json.loads(BRIEFS[stage].read_bytes())
    seal(stage, rec["seal"])
    data = inputs.read(measurements(stage))
    if rec != receipt(stage, rec["seal"], rows, data):
        raise ValueError("Nonmatching response archive")
    return data
