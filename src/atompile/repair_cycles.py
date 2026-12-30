"""Read complete atomic histories for four independent equal-mass repair candidates."""

from __future__ import annotations

import json

import numpy as np

from . import repair_sequences as rule
from . import repeated_loads as original

NAME = "repair-cycles"
joined = original.joined
DIRECTORY = joined.root(NAME)
MODES = rule.seq.MODES
ROLES = rule.ROLES
PLANS = dict(
    rules="rules-repair-sequences",
    prior="steady-patch",
    mapping="rim-patch-plan",
    opposed="opposed-loads-plan",
    drawing="return-exchange-plan",
    service="service-loads-plan",
    score="repair-sequences",
)
COUNTS = dict(
    plans=dict(settings=len(PLANS)),
    references=dict(previous=1),
    rotors=dict(geometry=5),
    trials=dict.fromkeys(MODES, 4),
    cycles=dict.fromkeys(MODES, 96),
)
LIMITS = dict.fromkeys(MODES, 196)


def evidence(root=DIRECTORY, *, sha256=None):
    return joined.snapshot(root, NAME, sha256, COUNTS, LIMITS)


def profiles(d):
    targets = d["rules"]["gears"]
    source = d["drawing"]["children"]
    settings = d["service"]["calibration"]
    keep = {}
    for role in ROLES:
        q = source[int(role.split("-")[1])]
        if targets[role] != q["carbon_sha256"]:
            raise ValueError("Changed material")
        keep[targets[role]] = original.base.score.profile(q, settings)
    return keep


def validate(d, pins):
    cfg = d["rules"]
    rule.validate(cfg, d["prior"])
    if (
        pins["rules"] != rule.RULES
        or d["score"]["protocol"] != rule.RULES
        or d["score"]["version"] != "repair-sequences-1"
        or cfg["sources"]["reports/steady-patch.json"] != pins["prior"]
        or cfg["sources"]["reports/steady-patch.json.gz"] != d["prior"]["records"]
        or cfg["sources"]["configs/steady-patch.json"] != d["prior"]["protocol"]
        or d["prior"]["protocol"] != rule.anchor.PIN
        or d["mapping"]["rules"] != rule.anchor.patch.RULES
        or len(profiles(d)) != 4
    ):
        raise ValueError("Wrong trial conditions or continuous loading protocol")
    for gear in cfg["gears"].values():
        prior = next(v for v in d["prior"]["bodies"].values() if v["carbon_sha256"] == gear)
        baseline = rule.seq.p.cycles(prior)
        if len(baseline) != 24 or not all(a["passed"] for a in baseline.values()):
            raise ValueError("Expected all 24 independent passes")
        ids = d["mapping"]["links"][gear]["core"]
        if len(ids) != 29 or len(set(ids)) != 29:
            raise ValueError("Wrong patch identity")


def plans(db):
    d, pins = joined.documents(db, PLANS)
    validate(d, pins)
    return d


def inventory(db, d=None):
    d = plans(db) if d is None else d
    profiles_by_id = profiles(d)
    stock = original.st.inventory(db)
    if set(stock) != {"S8", *profiles_by_id}:
        raise ValueError("Different roster")
    for name, expected in profiles_by_id.items():
        if (
            len(stock[name]["atomic_numbers"]) != expected["follower_atoms"]
            or stock[name]["pair_mDa"] != expected["mass_mDa"]
        ):
            raise ValueError("Changed shape")
    return stock


def score(d, prior, data):
    """Reconstruct the protocol verdict using only compact records."""
    report = rule.report(
        d["rules"], d["prior"], data, profiles(d), d["opposed"], prior, d["mapping"]
    )
    if any(d["score"][k] != v for k, v in report.items()):
        raise ValueError("Changed series or patch grade")
    return report


def cycles_table(report, mode):
    for role in ROLES:
        subject = report["results"][role]
        path = subject["paths"][mode]
        markers = path["patch"]["points"]
        missing = dict(shape="missing", distance=None)
        for i, step in enumerate(path["summary"]["points"], 1):
            drift = step["cumulative"]
            shape = markers.get("off-" + str(i), missing)
            radius = shape["distance"]
            yield dict(
                role=role,
                gear=subject["gear"],
                index=i,
                torque_pN_nm=rule.seq.torque(step["level"], step["axis"]),
                drift_A=drift["max_A"] if drift else None,
                energy_change_eV=drift["change_eV"] if drift else None,
                within=drift["within"] if drift else None,
                independent=True,
                before=markers.get("start" if i == 1 else "off-" + str(i - 1), missing)["shape"],
                loaded=markers.get("on-" + str(i), missing)["shape"],
                after=shape["shape"],
                distance_from_A=radius["A"] if radius else None,
                distance_from_B=radius["B"] if radius else None,
                patch_pass=shape["shape"] == "A",
                **{k: v for k, v in step.items() if k != "cumulative"},
            )


def cycles(db, mode="descending"):
    if mode not in MODES:
        raise ValueError("Select ascending or descending")
    yield from joined.rows(db, "cycles", mode)


def trials(db, mode="descending", d=None):
    if mode not in MODES:
        raise ValueError("Unknown cycle order")
    d = plans(db) if d is None else d
    offset = 0
    for role, v in zip(ROLES, joined.rows(db, "trials", mode), strict=True):
        gear = d["rules"]["gears"][role]
        raw = json.loads(v["record_json"])
        if (
            (v["study"], v["level"], v["gear"]) != (mode, role, gear)
            or (raw["mode"], raw["role"], raw["gear"]) != (mode, role, gear)
            or v["first_state"] != offset
            or v["pair_mDa"] != rule.anchor.task.MASS
            or not 0 < v["saved"] <= 49
            or v["saved"] != sum(q["record"] is not None for *_, q in original.sequence(raw))
            or v["saved"] != len(json.loads(v["patch_json"]))
        ):
            raise ValueError("Misfiled or incomplete trial")
        offset += v["saved"]
        yield v
    if offset != db.counts["states"][mode]:
        raise ValueError("Unassigned state")


def replay(db):
    """Check all compact scores. Use points as well to verify the individual atom states."""
    d = plans(db)
    (prior,) = joined.rows(db, "references", "previous")
    if prior["source"] != "steady-patch":
        raise ValueError("Wrong independent records")
    measured = {role: {} for role in ROLES}
    for mode in MODES:
        for v in trials(db, mode, d):
            measured[v["level"]][mode] = dict(
                trial=json.loads(v["record_json"]), patches=json.loads(v["patch_json"])
            )
    report = score(d, json.loads(prior["record_json"]), measured)
    for mode in MODES:
        if list(cycles(db, mode)) != list(cycles_table(report, mode)):
            raise ValueError("Different per-cycle grades")
    return report


def points(db, item, *, stock=None, docs=None):
    """Check and yield each state in path order, including the initial point."""
    if item["study"] not in MODES:
        raise ValueError("Unknown path")
    d = plans(db) if docs is None else docs
    rotor = (inventory(db, d) if stock is None else stock)[item["gear"]]
    if item["gear"] != d["rules"]["gears"][item["level"]]:
        raise ValueError("Different edit")
    patches = json.loads(item["patch_json"])
    core = d["mapping"]["links"][item["gear"]]["core"]
    states = original.path_points(item, rotor, joined.slice_rows(db, item), d)
    for point in states:
        if point.step == "zero":
            tag = "start"
        else:
            n = str(int(point.name.split("-")[1]))
            tag = ("on-" if point.step == "load" else "off-") + n
        patch = patches.pop(tag, None)
        if (
            patch is None
            or patch["state"] != point.record["state_sha256"]
            or not np.array_equal(point.data[core, :3], patch["xyz"])
        ):
            raise ValueError("Patch does not match atomic state")
        yield point
    if patches:
        raise ValueError("Unused patch")
