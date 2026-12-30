"""Link static compliance and rigid drive histories for three carbon inventories."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from . import balanced_gears as gears
from . import compact_drive as joint
from . import rim_results

PLAN = "336420905e661ba8be9956e2945b0696353d383c3c0d8f79ef8c6f4ba4c065bc"
RULES = "86b167865f25ca2d06ca787eac56a0ff659bea396195b2cd57f7ce97497a4ed4"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def task(db):
    (row,) = gears.rows(db, "drive", "compact")
    if digest(row["plan_json"]) != PLAN or digest(row["rules_json"]) != RULES:
        raise ValueError("Different motion experiment")
    return json.loads(row["plan_json"]), json.loads(row["rules_json"]), row["payload"]


def layouts(plan):
    """Compact Drive uses exactly the eight starts of the size experiment."""
    return {
        key: dict(
            id=key,
            study="size",
            motions=True,
            moment_Da_A2=plan["drawings"][key]["moment_Da_A2"],
            mounts=[dict(name=m, **plan["drawings"][key]["mounts"][m]) for m in joint.MOUNTS],
        )
        for key in joint.NAMES
    }


def connect(plan, compact, rules):
    selected = joint.choose(compact, rules)
    if (
        selected != plan["selection"]
        or compact["driver"] != plan["driver"]
        or plan["load_pN_nm"] != 925
        or set(plan["drawings"]) != set(joint.NAMES)
    ):
        raise ValueError("Different compact selection")
    for name, uid in selected["selected"].items():
        target = plan["drawings"][name]
        if (
            target["carbon_sha256"] != uid
            or any(target[k] != v for k, v in compact["finalists"][uid].items())
            or set(target["mounts"]) != set(joint.MOUNTS)
        ):
            raise ValueError("Different compact structure")


def rotor(plan, trial, stock, name):
    if name not in joint.NAMES:
        raise ValueError("Unexpected gear")
    expected = plan["drawings"][name]
    if (
        trial["study"] != "compact"
        or trial["mask"] != 975
        or trial["carbon_sha256"] != expected["carbon_sha256"]
        or trial["follower"] != expected["follower"]
        or gears.stamp(stock.driver) != plan["driver"]
    ):
        raise ValueError("Different shape or driver")
    shape = stock.drawing(trial)
    if (
        shape.mesh.follower.inertia != expected["moment_Da_A2"]
        or shape.pair_mDa != expected["mass_mDa"]
    ):
        raise ValueError("Different physical drawing")
    return replace(
        shape,
        name=name,
        starts=8,
        mounts=tuple((k, expected["mounts"][k]["span_A"]) for k in joint.MOUNTS),
    )


def drawing(db, name):
    """Rebuild the nominal geometry. Pass a seated launch row to drawing.launch."""
    if name not in joint.NAMES:
        raise ValueError("Unknown drive drawing")
    plan, _, _ = task(db)
    shapes = {v["id"]: v for v in gears.trials(db, "compact")}
    return rotor(plan, shapes[plan["selection"]["selected"][name]], gears.Stock.read(db), name)


def restore(items, plan, rules, expected):
    groups = list(rim_results.grouped(items, "size", layouts(plan), rules))
    raw = json.dumps(groups, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if digest(raw) != expected or len(groups) != 96:
        raise ValueError("Different rigid launch history")
    return groups


def scores(db):
    """Recover the two separate tests. One mounting must handle every requested start."""
    plan, rules, stamp = task(db)
    settings, selections = gears.inputs(db)
    connect(plan, selections["compact"], settings["balanced-rim"])
    groups = restore(gears.rows(db, "launches", "compact"), plan, rules, stamp)
    motion = joint.measurements(plan, rules, groups)
    elastic = gears.summaries(db, "compact")["drawings"]
    return dict(motion=motion, **joint.joined(plan, elastic, motion))
