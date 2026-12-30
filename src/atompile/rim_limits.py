"""Recover the load budget, each signed decision and the near-threshold checks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from . import conditioned_rim as conditioned
from . import guide, tables
from . import path_results as paths
from . import rim_signals as signals
from . import service_loads as service
from . import torque_precision as precision
from .shim_results import rows
from .snapshot import Snapshot

op = paths.op
rt = precision.trial
DIRECTORY = tables.DEFAULT / "rim-limits"
STUDIES = ("opposed", "paths", "service", "threshold", "precision", "conditioned")
TRIALS = dict(opposed=4, paths=10, service=36, threshold=3, precision=1, conditioned=2)
TESTS = dict(opposed=40, paths=100, service=288, threshold=24, precision=14, conditioned=20)
MAXIMUM = dict(opposed=84, paths=210, service=612, threshold=51, precision=16, conditioned=42)
PLANS = ("opposed", "paths", "service", "sharing", "bounds", "arcs")


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("rim-limits", {}).get("manifest")
    if not signals.warm_rim.valid_hex(sha256):
        raise ValueError("Need a trusted Rim Limits manifest")
    db = Snapshot(root, sha256=sha256)
    counts = db.counts
    small = dict(
        rotors=dict(geometry=18),
        plans=dict(settings=len(PLANS)),
        proposals=dict(search=2304),
        trials=TRIALS,
        loads=TESTS,
    )
    states = counts.get("states", {})
    if (
        {k: v for k, v in counts.items() if k != "states"} != small
        or any(k not in STUDIES or not 1 <= n <= MAXIMUM[k] for k, n in states.items())
        or states.get("threshold") != 51
        or states.get("precision") != 16
        or states.get("conditioned", 0) < 2
    ):
        raise ValueError("Unexpected service envelope or measurement counts")
    return db


def plans(db):
    items = {}
    for item in rows(db, "plans", "settings"):
        key = item["name"]
        if key in items or not signals.warm_rim.valid_hex(item["sha256"]):
            raise ValueError("Invalid plan reference")
        if hashlib.sha256(item["content"].encode()).hexdigest() != item["sha256"]:
            raise ValueError("Changed plan document")
        items[key] = item
    if tuple(items) != PLANS:
        raise ValueError("Incomplete plans")
    doc = {k: json.loads(v["content"]) for k, v in items.items()}
    if (
        doc["paths"]["parent"] != items["opposed"]["sha256"]
        or doc["service"]["nominees"] != items["paths"]["sha256"]
        or doc["service"]["controls"] != items["opposed"]["sha256"]
        or doc["bounds"]["plan"] != items["sharing"]["sha256"]
        or doc["arcs"]["limits"] != doc["opposed"]["limits"]
    ):
        raise ValueError("Changed reference measurements")
    paths.verify(doc["paths"])
    rt.allocations(doc["sharing"], doc["bounds"])
    return doc


def trials(db, study):
    if study not in STUDIES:
        raise ValueError("Unknown measurement")
    total = 0
    ids = set()
    for item in rows(db, "trials", study):
        token = (item["level"], item["gear"])
        if (
            token in ids
            or item["first_state"] != total
            or item["saved"] < 0
            or not signals.warm_rim.valid_hex(item["drawing"])
            or item["study"] != study
        ):
            raise ValueError("Repeated trial or wrong atom offsets")
        ids.add(token)
        total += item["saved"]
        yield item
    if total != db.counts["states"].get(study, 0) or len(ids) != TRIALS[study]:
        raise ValueError("Incomplete trial list")


def records(db, study):
    seq = list(trials(db, study))
    if study == "precision":
        if len(seq) != 1 or seq[0]["gear"] != precision.NAME:
            raise ValueError("Wrong precision drawing")
        return json.loads(seq[0]["record_json"])
    info = {}
    for item in seq:
        r = json.loads(item["record_json"])
        if r["name"] != item["gear"] or r.get("level") != item["level"]:
            raise ValueError("Changed drawing link")
        dest = info.setdefault(r["level"], {}) if study == "service" else info
        dest[r["name"]] = r
    return info


def observations(study, docs, records, prior=None):
    initial = docs["opposed"]
    fields, limits = initial["fields"], initial["limits"]
    if study == "opposed":
        return op.score(initial["roster"], records, fields, limits)
    if study == "conditioned" and prior is not None:
        return conditioned.score(initial, prior, records)
    if study == "paths":
        return paths.report(docs["paths"], records, fields, limits)
    if study == "service":
        if prior is None:
            raise ValueError("Need the calibration measurements")
        calibration = observations("opposed", docs, prior)
        predicted = service.predict(initial, calibration, docs["paths"])
        plan = docs["service"]
        if any(plan[k] != v for k, v in predicted.items()):
            raise ValueError("Different service grid or predictions")
        return service.score(plan, records, fields, limits)
    if study == "threshold":
        return rt.grades(docs["sharing"], docs["bounds"], records, limits)
    if study == "precision" and prior is not None:
        return precision.reduce_points(records, prior, limits)
    raise ValueError("Unknown study or missing prior")


def row(gear, level, axis, n, shares, z, *, predicted=None):
    valid = z.get("valid", z["status"] == "resolved")
    angle = z["along_mdeg"]
    return dict(
        gear=gear,
        level=level,
        axis=axis,
        torque_pN_nm=n,
        shares=shares,
        status=z["status"],
        actual_pN_nm=z["actual_pN_nm"],
        deflection_mdeg=angle,
        prediction_mdeg=z.get("estimate_mdeg", predicted),
        margin_mdeg=service.margin(angle) if valid else None,
        returned=z["returns"],
        passed=z["passed"],
    )


def load_rows(study, docs, raw, grades):
    """Flatten signed loads. Refinements have no new unload trial."""
    if study in ("opposed", "paths", "conditioned"):
        for gear in sorted(raw):
            layouts = grades["gears"][gear]["layouts"]
            for pair in op.GROUPS:
                for item in layouts[pair]["directions"]:
                    yield row(gear, None, pair, item["load"], op.layout(pair), item)
    elif study == "service":
        for level in service.LEVELS:
            for gear in sorted(raw[level]):
                v = grades["bodies"][gear]["levels"][level]
                for pair, sign in service.AXES:
                    step = v["directions"][service.key(pair, sign)]
                    yield row(gear, level, pair, step["load"], op.layout(pair), step)
    elif study == "threshold":
        for gear in sorted(raw):
            assignment = raw[gear]["shares"]
            for offset in rt.OFFSETS:
                torque = str(rt.CENTERS[gear] + offset)
                case = grades["bodies"][gear]["settings"][torque]
                for v in case["directions"]:
                    yield row(gear, None, "balanced", v["load"], assignment, v)
    elif study == "precision":
        w = rt.allocations(docs["sharing"], docs["bounds"])[precision.NAME]["shares"]
        for level, items in precision.schedule().items():
            for n in items:
                if not n:
                    continue
                label = level + "." + str(n)
                info = grades["rows"][label]
                state = raw[label]["record"]
                step = dict(
                    status=info["status"],
                    valid=info["inside"] is not None,
                    along_mdeg=info["angle_mdeg"],
                    actual_pN_nm=state["axial_pN_nm"] if state else None,
                    returns=None,
                    passed=None,
                )
                yield row(
                    precision.NAME, level, "balanced", n, w, step, predicted=info["original_mdeg"]
                )
    else:
        raise ValueError("Unexpected load table")


def grade(db, study):
    docs = plans(db)
    raw = records(db, study)
    parent = {"service": "opposed", "conditioned": "opposed", "precision": "threshold"}.get(study)
    prior = records(db, parent) if parent else None
    result = observations(study, docs, raw, prior)
    expected = list(load_rows(study, docs, raw, result))
    if len(expected) != TESTS[study] or expected != list(rows(db, "loads", study)):
        raise ValueError("Changed saved decisions")
    return result


def design_event(db, *, savings=0, levels=service.LEVELS, method=None):
    """Among nominees under a mass cap, minimize pair mass at specified loads."""
    if (
        type(savings) is not int
        or not 0 <= savings < 100
        or method not in (*paths.METHODS, None)
        or not levels
        or len(set(levels)) != len(levels)
        or not set(levels) <= set(service.LEVELS)
    ):
        raise ValueError("Choose a mass saving, method and one or more distinct settings")
    report = grade(db, "service")
    grid = plans(db)["service"]["torques"]
    cap = paths.REFERENCE * (100 - savings) // 100
    fixed = {
        k: v
        for k, v in report["bodies"].items()
        if v["arm"] != "control" and v["mass_mDa"] <= cap and (method is None or v["arm"] == method)
    }
    return dict(
        limit_mDa=cap,
        required_pN_nm=[grid[k] for k in levels],
        nominees=sorted(fixed),
        **service.winners(fixed, lambda r: all(r["levels"][k]["passed"] for k in levels)),
    )


def selection(db):
    """Check all trial IDs, candidates and the tie order for the ten nominations."""
    plan = plans(db)["paths"]
    groups = {}
    statuses = Counter()
    for item in rows(db, "proposals", "search"):
        arm = item["method"]
        seq = groups.setdefault((arm, item["seed"]), [])
        source = json.loads(item["proposal_json"])
        if (
            arm not in paths.METHODS
            or item["id"] != len(seq)
            or item["id"] != source["id"]
            or item["seed"] != source["seed"]
            or item["status"] != source["status"]
            or item["parent"] != source["parent"]
            or item["target_percent"] != source["target_percent"]
            or any(
                item[k] != source.get(k) for k in ("carbon_sha256", "removed", "mass_mDa", "k_A2")
            )
        ):
            raise ValueError("Changed proposal")
        if item["status"] == "measured":
            ids = item["removed"]
            if (
                sorted(set(ids)) != ids
                or hashlib.sha256(np.array(ids, dtype="<i8").tobytes()).hexdigest()
                != item["carbon_sha256"]
            ):
                raise ValueError("Different carbon set")
            paths.stiffness(item["k_A2"])
        statuses[item["status"]] += 1
        seq.append(item)
    if (
        len(groups) != 6
        or any(len(v) != 384 for v in groups.values())
        or {arm + "." + str(seed) for arm, seed in groups} != set(plan["by_seed"])
    ):
        raise ValueError("Unexpected proposal groups")
    for m in paths.METHODS:
        entries = [
            z for (arm, _), g in groups.items() if arm == m for z in g if z["status"] == "measured"
        ]
        for k in paths.TARGETS:
            eligible = [r for r in entries if r["mass_mDa"] * 100 <= paths.REFERENCE * (100 - k)]
            win = min(eligible, key=lambda r: (-min(r["k_A2"]), r["mass_mDa"], r["seed"], r["id"]))
            tag = win["carbon_sha256"]
            slot = plan["slots"][m][str(k)]
            if (
                slot != dict(seed=win["seed"], id=win["id"], tag=tag)
                or plan["nominees"][tag]["removed"] != win["removed"]
                or plan["nominees"][tag]["k_A2"] != win["k_A2"]
            ):
                raise ValueError("Changed finalist")
    return dict(sorted(statuses.items()))
