"""Read each uninterrupted Light Drive trial and recover the comparison on matched starts."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import islice, product

from . import light_machines as m

d, rule, shaft = m.d, m.rule, m.shaft
rows, encode = m.rows, m.encode
split = m.SPLIT


def setting(i, key, mount, src, moment, driver):
    """The five nominees inherit the exact Move 42 fixture and drive program."""
    name, arm, j, step, direction = key
    control = name in m.CONTROLS
    if (
        arm != rule.ARM
        or j not in d.POSITIONS
        or step not in d.STEPS
        or direction not in d.DIRECTIONS
        or type(mount) is not int
        or not 0 <= mount < len(d.MOUNTS)
        or not control
        and (name in d.NAMES or mount != rule.MOUNT)
        or name == d.TARGET
        and mount != rule.MOUNT
        or not math.isclose(
            src["driver_inertia_ev_ps2"], driver * d.brake.DA_A2_TO_EV_PS2, rel_tol=1e-11
        )
    ):
        raise ValueError("Different driver, bearing or start")
    # The drive program checks the geometry-dependent inertia of THIS
    # follower. Its fixture name supplies only position, timing and brake.
    fixture = name if control else d.TARGET
    row = shaft.setting(i, (fixture, arm, j, step, direction), {fixture: mount}, src, moment)
    return dict(row, drawing=name)


def paired(panel, name, data):
    """Retain a zero for every unmatched success, including in the worst-start comparison."""
    for j, direction in product(d.POSITIONS, d.DIRECTIONS):
        (i, a), (k, b) = [data[name, rule.ARM, j, step, direction] for step in d.STEPS]
        ok = a["ok"] and b["ok"]
        yield dict(
            panel=panel,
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


def contrast(scores, mass, control, control_mass):
    a, b = d.aggregate(scores, mass), d.aggregate(control, control_mass)
    return dict(
        **d.pair_delta(scores, control),
        mass_saved_mDa=control_mass - mass,
        passes_gained=a["passing"] - b["passing"],
        mean_work_change_eV=a["mean_eV"] - b["mean_eV"],
        specific_work_change_eV_per_kDa=a["mean_eV_per_kDa"] - b["mean_eV_per_kDa"],
        mean_torque_change_pN_nm=a["torque_with_zeros_pN_nm"] - b["torque_with_zeros_pN_nm"],
    )


def check(rows_, item, mount, driver, start=0):
    """Reconstruct release, actions and trajectory records in their original integration order."""
    name = item["name"]
    moment = item["moment_Da_A2"]
    data, seated = {}, {}
    payload = []
    it = iter(rows_)
    measured = 0
    for key in rule.layout(name):
        obj = dict(key=list(key), rows={})
        for direction in d.DIRECTIONS:
            v = (*key, direction)
            row = next(it, None)
            if row is None:
                raise ValueError("Missing signed run")
            setup, trial, signal, intervals = row
            i = start + len(data)
            expected = setting(i, v, mount, json.loads(setup["settings_json"]), moment, driver)
            if expected != setup:
                raise ValueError("Different start")
            release, raw = shaft.recover(trial, signal)
            if seated.setdefault(key[2], release) != release:
                raise ValueError("Release changed across grid or sign")
            obj["release"] = release
            obj["rows"][direction] = raw
            t, h, series, grade = shaft.separate(setup, release, raw, moment)
            if t != trial or h != signal or series != intervals:
                raise ValueError("Motion columns changed")
            measured += sum(s["measured"] for s in series)
            data[v] = i, grade
        payload.append(obj)
    if next(it, None) is not None or len(data) != 64 or len(seated) != 16:
        raise ValueError("Expected 64 trajectories on 16 releases")
    return data, measured, hashlib.sha256(encode(payload).encode()).hexdigest()


def verify(name, desc, data, payload, docs):
    if name not in m.NAMES or (name in m.CONTROLS and name != desc["name"]):
        raise ValueError("Unexpected comparison wheel")
    raw = {k: g for k, (_, g) in data.items()}
    pairs = rule.paired(desc["name"], raw)
    if name in m.PANELS:
        note = docs[name + "_run"]
        result = rule.result(docs[name + "_pick"], raw)
        if payload != note["payload"] or result != note["result"]:
            raise ValueError("Recorded payload or score changed")
        return pairs, result
    if d.aggregate(pairs, desc["mass_mDa"]) != docs["result"]["controls"][name]["score"]:
        raise ValueError("Reference starts changed")
    return pairs, None


def replay(db):
    """Rebuild the equal-mass cohorts, evaluate all starts and recover the fixed control comparisons."""
    docs = m.plans(db)
    library = m.library(db, docs)
    motions = {}
    for name, a, b in (
        ("static loads", rows(db, "loads", "static"), m.loads(docs)),
        ("driven pairs", rows(db, "finalists", "geometry"), m.finalists(library, docs)),
    ):
        if list(a) != list(b):
            raise ValueError("Different " + name)
    stream = iter(shaft.records(db, split))
    periods = 0
    decision, comparisons = {}, {}
    expected = []
    per_wheel = {}
    driver = m.polar(library.lab.driver)
    for i, (panel, desc, mount) in enumerate(m.installed(docs)):
        group, measured, stamp = check(islice(stream, 64), desc, mount, driver, 64 * i)
        periods += measured
        expected.extend(paired(panel, desc["name"], group))
        motions[panel], grade = verify(panel, desc, group, stamp, docs)
        if grade is not None:
            decision[panel] = grade
        counts = d.aggregate(motions[panel], desc["mass_mDa"])
        per_wheel[panel] = dict(
            passing=counts["passing"],
            disagreed=len(counts["disagreements"]),
            measured=measured,
            payload=stamp,
        )
    if (
        next(stream, None) is not None
        or len(expected) != 224
        or list(rows(db, "matched", split)) != expected
    ):
        raise ValueError("Different launch pairing")
    final = rule.compare(decision)
    for panel in m.PANELS:
        comparisons[panel] = {
            key: contrast(
                motions[panel], rule.MASS, motions[key], docs["result"]["controls"][key]["mass_mDa"]
            )
            for key in m.CONTROLS
        }
    ref = docs["result"]
    if ref["decision"] != final or ref["comparisons"] != comparisons:
        raise ValueError("Static and dynamic comparison changed")
    return dict(
        candidates=len(library.cohort),
        static_passes=sum(r["passed"] for r in library.cohort.values()),
        distinct=len({r["follower_sha256"] for r in library.cohort.values()}),
        attempts=m.DRIVES,
        matched=len(expected),
        measured=periods,
        starts=per_wheel,
        qualified=final["qualified"],
        winners=final["winners"],
        best_floor_pN_nm=final["best_floor_pN_nm"],
    )
