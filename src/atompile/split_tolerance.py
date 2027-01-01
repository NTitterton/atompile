"""Reconstruct matched start, spacing and controller comparisons from Split Tolerance."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product

import numpy as np

from . import shaft_trials as shaft
from . import split_mount as mount

drive = mount.drive
joined = shaft.joined
rows, encode = shaft.rows, shaft.encode
NAME = "split-tolerance"
ROOT = joined.root(NAME)
SPLIT = "confirmation"
PLANS = dict(
    rules="rules-split-mount", parent="light-drive-evolved", child="split-drive", test="split-mount"
)
RAW = ("parent", "child", "test")
COUNT = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=3),
    starts={SPLIT: 512},
    trials={SPLIT: 512},
    signals={SPLIT: 512},
    intervals={SPLIT: 1536},
    matched={SPLIT: 256},
    tolerance={SPLIT: 64},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Split Tolerance manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != COUNT:
        raise ValueError("Wrong shaft comparison tables")
    return db


def require(d, h):
    doc = d["test"]
    cfg = d["rules"]
    earlier = d["child"]
    mount.nominal_check(earlier)
    if (
        h["rules"] != mount.PIN
        or doc["protocol"] != mount.PIN
        or doc["nominal"] != h["child"]
        or h["child"] != cfg["sources"]["reports/split-drive.json"]
        or h["parent"] != earlier["reference"]
        or h["parent"] != cfg["sources"]["reports/light-drive-evolved.json"]
        or d["parent"]["drawing"] != earlier["drawings"][mount.PARENT]
        or d["parent"]["result"] != earlier["reference_result"]
        or tuple(cfg["wheels"]) != mount.WHEELS
        or [earlier["drawings"][k]["follower"] for k in mount.WHEELS] != cfg["followers"]
        or set(earlier["drawings"]) != set(mount.WHEELS)
        or doc["measured"] != 384
        or doc["repeated"] != 384
        or doc["reused"] != 128
        or any(not joined.valid(d[k]["archive"]) for k in RAW)
    ):
        raise ValueError("Unmatched drive or measurement panel")
    return doc


def polar(body):
    return float(np.dot(np.where(body.z == 6, 12.011, 1.008), np.sum(body.x[:, :2] ** 2, axis=1)))


def shapes(records, drawings):
    parts = {}
    driver = drawings[mount.PARENT]
    for record in records:
        name = record["gear"]
        if name in parts or name not in ("S8", *mount.WHEELS):
            raise ValueError("Repeated or extra rotor")
        spec, key = (driver, "driver") if name == "S8" else (drawings[name], "follower")
        parts[name] = shaft.body(record, dict(signature=spec[key], atoms=spec[key + "_atoms"]))
    if set(parts) != {"S8", *mount.WHEELS}:
        raise ValueError("Missing drive geometry")
    for k in mount.WHEELS:
        spec = drawings[k]
        follower = parts[k]
        mass = sum(int(np.where(b.z == 6, 12011, 1008).sum()) for b in (parts["S8"], follower))
        if (
            spec["driver"] != driver["driver"]
            or spec["driver_atoms"] != len(parts["S8"].z)
            or spec["name"] != k
            or spec["mass_mDa"] != mass
            or mount.MASS[k] != mass
            or not math.isclose(polar(follower), spec["moment_Da_A2"], rel_tol=1e-11)
        ):
            raise ValueError("Different assembly or inertia")
    return parts


def library(db):
    """Only plans and rotors are needed to reconstruct the three local frames."""
    d, h = joined.documents(db, PLANS)
    require(d, h)
    return shapes(rows(db, "rotors", "geometry"), d["child"]["drawings"])


def groups():
    for wheel in mount.WHEELS:
        yield from mount.light.layout(wheel)
    yield from mount.schedule()


def setting(i, key, src, moment, driver):
    name, arm, j, step, direction = key
    if (
        name not in mount.WHEELS
        or arm not in mount.PROFILES
        or j not in drive.POSITIONS
        or step not in drive.STEPS
        or direction not in drive.DIRECTIONS
        or not math.isclose(
            src["driver_inertia_ev_ps2"], driver * drive.brake.DA_A2_TO_EV_PS2, rel_tol=1e-11
        )
    ):
        raise ValueError("Changed drawing, opening or drive inputs")
    # Both wheels inherit the same mounting. Supply the actual follower's inertia.
    target = drive.TARGET
    setup = shaft.setting(
        i, (target, arm, j, step, direction), {target: mount.INDEX[name]}, src, moment
    )
    return dict(setup, drawing=name)


def matches(grades, ids):
    """Keep failures, including every disagreement between the step sizes."""
    for name, arm, j, direction in product(
        mount.WHEELS, mount.PROFILES, drive.POSITIONS, drive.DIRECTIONS
    ):
        marks = grades[name][arm, j, direction]
        a, b = (marks[step] for step in drive.STEPS)
        i, k = (ids[name, arm, j, step, direction] for step in drive.STEPS)
        ok = a["ok"] and b["ok"]
        yield dict(
            panel=arm,
            drawing=name,
            position=j,
            direction=direction,
            coarse_id=i,
            fine_id=k,
            passed=ok,
            disagreed=a["ok"] != b["ok"],
            first_passed=a["first"] and b["first"],
            work_eV=min(a["work_eV"], b["work_eV"]) if ok else 0.0,
            uniform_eV=min(a["uniform_eV"], b["uniform_eV"]) if ok else 0.0,
            mean_torque_pN_nm=min(a["torque_pN_nm"], b["torque_pN_nm"]) if ok else 0.0,
            input_upper_eV=max(a["supply_eV"], b["supply_eV"]) if ok else None,
        )


def tolerance(paired):
    """One row per wheel and signed opening. Keep immediate full torque separate."""
    table = {(r["drawing"], r["panel"], r["position"], r["direction"]): r for r in paired}
    if len(table) != len(paired) or len(table) != 256:
        raise ValueError("Missing or repeated launch pair")
    for name, j, way in product(mount.WHEELS, drive.POSITIONS, drive.DIRECTIONS):
        hits = {arm: table[name, arm, j, way] for arm in mount.PROFILES}
        yield dict(
            drawing=name,
            position=j,
            direction=way,
            **{arm: hits[arm]["passed"] for arm in mount.PROFILES},
            complete=all(hits[k]["passed"] for k in mount.FEEDBACK),
            min_work_eV=min(hits[k]["work_eV"] for k in mount.FEEDBACK),
            disagreed=sum(int(r["disagreed"]) for r in hits.values()),
        )


def coverage(db):
    """Rebuild the primary count using only tolerance/confirmation."""
    counts = {}
    stream = iter(rows(db, "tolerance", SPLIT))
    for name in mount.WHEELS:
        kept = []
        for key in mount.STARTS:
            r = next(stream, None)
            if (
                r is None
                or (r["drawing"], r["position"], r["direction"]) != (name, *key)
                or any(type(r[k]) is not bool for k in mount.PROFILES)
                or r["complete"] != all(r[k] for k in mount.FEEDBACK)
                or not 0 <= r["min_work_eV"] <= 81
                or not r["complete"]
                and r["min_work_eV"] != 0
                or not 0 <= r["disagreed"] <= 4
            ):
                raise ValueError("Invalid run or spacing order")
            if r["complete"]:
                kept.append(list(key))
        counts[name] = kept
    if next(stream, None) is not None:
        raise ValueError("Extra tolerance record")
    return counts


def replay(db):
    """Recreate all release states, controls, pass flags and scores from public tables."""
    d, h = joined.documents(db, PLANS)
    doc = require(d, h)
    drawings = d["child"]["drawings"]
    parts = shapes(rows(db, "rotors", "geometry"), drawings)
    driver = polar(parts["S8"])
    inputs = iter(shaft.records(db, SPLIT))
    results = {k: {} for k in mount.WHEELS}
    origins = {}
    ids = {}
    payloads = {k: [] for k in ("test", *mount.WHEELS)}
    real = steps = control = 0
    for key in groups():
        name, arm, j, step = key
        moment = drawings[name]["moment_Da_A2"]
        group = dict(key=list(key), rows={})
        fresh = arm != mount.OLD
        for sign in drive.DIRECTIONS:
            key5 = (*key, sign)
            row = next(inputs, None)
            if row is None or key5 in ids:
                raise ValueError("Missing or duplicate start")
            setup, trial, signals, series = row
            i = len(ids)
            if setting(i, key5, json.loads(setup["settings_json"]), moment, driver) != setup:
                raise ValueError("Changed starting conditions")
            ids[key5] = i
            release, raw = shaft.recover(trial, signals)
            origin = (name, setup["span_A"], j)
            if origins.setdefault(origin, release) != release:
                raise ValueError("Release changed across matching trials")
            group["release"] = release
            group["rows"][sign] = raw
            t, q, intervals, g = shaft.separate(setup, release, raw, moment)
            if (t, q, intervals) != (trial, signals, series):
                raise ValueError("Invalid signal, grade, or interval")
            real += sum(x["measured"] for x in series)
            if fresh:
                steps += g["steps"]
                control += g["controller_steps"]
            results[name].setdefault((arm, j, sign), {})[step] = g
        payloads["test" if fresh else name].append(group)
    if next(inputs, None) is not None or len(origins) != 96 or len(ids) != 512:
        raise ValueError("Unexpected release or start count")

    def stamp(raw):
        return hashlib.sha256(encode(raw).encode()).hexdigest()

    if (
        stamp(payloads[mount.PARENT]) != d["parent"]["payload"]
        or stamp({mount.CHILD: payloads[mount.CHILD]}) != d["child"]["payload"]
        or stamp(payloads["test"]) != doc["payload"]
        or steps != doc["steps"]
        or control != doc["controller_steps"]
    ):
        raise ValueError("Original simulation payloads do not match")
    paired = list(matches(results, ids))
    coverage_rows = list(tolerance(paired))
    if (
        list(rows(db, "matched", SPLIT)) != paired
        or list(rows(db, "tolerance", SPLIT)) != coverage_rows
    ):
        raise ValueError("Different signed comparison")
    value = mount.compare(results)
    kept = coverage(db)
    if any(doc[k] != v for k, v in value.items()) or any(
        doc["scores"][name]["complete"] != v for name, v in kept.items()
    ):
        raise ValueError("Paired results do not reproduce")
    return dict(
        launches=len(ids),
        poses=len(origins),
        measured_intervals=real,
        passed=sum(int(x["passed"]) for x in paired),
        disagreed=sum(int(x["disagreed"]) for x in paired),
        kept={k: len(v) for k, v in kept.items()},
        decision=value["decision"],
    )
