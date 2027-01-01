"""Read shaft placements and replay matched starts from the archived tables alone."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product

import numpy as np

from . import common_drive as drive
from . import drive_balance as balance
from . import load_tables as joined
from . import loaded_gears as bodies
from . import startup_readings as readings
from . import tooth_launches as geometry

NAME = "shaft-trials"
ROOT = joined.tables.DEFAULT / NAME
PLANS = dict(
    rules="rules-common-drive", calibration="common-drive-mounts", confirmation="common-drive"
)
SPLIT = dict(calibration="calibrate", confirmation="confirm")
NUM = dict(zip(SPLIT, drive.CASES, strict=True))
SIZES = dict(
    plans=dict(settings=len(PLANS)),
    rotors=dict(geometry=5),
    starts=NUM,
    trials=NUM,
    signals=NUM,
    intervals=dict(calibration=2496, confirmation=3072),
    matched=dict(confirmation=512),
    placements=dict(calibration=156),
)
encode = readings.encode
rows = joined.rows


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Shaft Trials digest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != SIZES:
        raise ValueError("Changed Shaft Trials counts")
    return db


def require(docs, pins):
    rules = docs["rules"]
    short, long = (docs[s] for s in SPLIT)
    if pins["rules"] != drive.PIN:
        raise ValueError("Changed comparison protocol")
    drive.validate(rules)
    for s, stage in SPLIT.items():
        doc = docs[s]
        if (
            doc["protocol"] != drive.PIN
            or doc["stage"] != stage
            or doc["version"] != rules["version"]
            or doc["attempts"] != NUM[s]
            or doc["drawings"] != short["drawings"]
            or doc["selection"] != short["selection"]
            or not all(joined.valid(doc[k]) for k in ("archive", "payload"))
        ):
            raise ValueError("Mismatched comparison stages")
    if (
        short["selection_sha256"] is not None
        or long["selection_sha256"] != pins["calibration"]
        or long["matched"] != 64
        or not all(joined.valid(long.get(k)) for k in ("confirmation", "balance"))
    ):
        raise ValueError("Missing frozen installation choices")
    for name in drive.NAMES:
        item = short["drawings"][name]
        if (
            item["name"] != name
            or rules["driver"] != dict(atoms=item["driver_atoms"], signature=item["driver"])
            or rules["followers"][name]
            != dict(
                atoms=item["follower_atoms"], signature=item["follower"], pair_mDa=item["mass_mDa"]
            )
        ):
            raise ValueError("Changed moving pair")
    drive.layout("confirm", short["selection"])
    return docs


def plans(db):
    return require(*joined.documents(db, PLANS))


def body(record, spec):
    z, x = joined.st.atoms.numbers_and_positions(record)
    if (
        len(z) != spec["atoms"]
        or geometry.signature(record) != record["sha256"]
        or record["sha256"] != spec["signature"]
    ):
        raise ValueError("Wrong number, order or coordinates of atoms")
    edges = np.asarray(record["bond_index"], dtype=np.int64)
    centers = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
    return bodies.Body(z, x, edges, centers)


def library(db):
    """Local coordinates and zero-based bonds for all five distinct parts."""
    rules = plans(db)["rules"]
    specs = {"S8": rules["driver"], **rules["followers"]}
    out = {}
    for rec in rows(db, "rotors", "geometry"):
        name = rec["gear"]
        if name not in specs or name in out:
            raise ValueError("Unexpected rotor")
        out[name] = body(rec, specs[name])
    if set(out) != set(specs):
        raise ValueError("Missing rotor")
    return out


def assembly(shapes, start, release):
    """Return the two gears at release. An unseated attempt has no launch pose."""
    phase = release["angle"]
    if phase is None:
        return None
    return bodies.Assembly(
        shapes["S8"].rotated(start["driver_rad"]),
        shapes[start["drawing"]].rotated(
            math.pi + math.tau / 16 * (0.5 + start["register"] + phase)
        ),
        np.array([start["span_A"], 0.0, start["axial_A"]]),
    )


def setting(i, key, selection, src, moment):
    """Use the requested drive and mounting only. Exclude all setup measurements."""
    name, arm, j, panel, sign = key
    span, axial, method, count = drive.location(name, arm, selection)
    if name not in drive.NAMES or sign not in drive.DIRECTIONS:
        raise ValueError("Unknown wheel or direction")
    index, _, register = readings.motion.indices(j)
    dt = {"5fs": 0.005, "1.25fs": 0.00125}[panel]
    motor = 535 if sign == drive.DIRECTIONS[0] else -535
    fixed = dict(
        version="constant-torque-v1",
        cold=True,
        pitches=16,
        ratio=0.5,
        gain=1.0,
        dt_ps=dt,
        requested_steps=round(672 / dt),
        torque_pn_nm=motor,
        clock=register,
        span_angstrom=span,
        axial_angstrom=axial,
        request=dict(support_nn=8, scale=1.0, loads=[motor * 2]),
    )
    t = math.tau / 672
    calculated = dict(
        follower_inertia_ev_ps2=moment * drive.brake.DA_A2_TO_EV_PS2,
        target_driver_rad_ps=math.copysign(2 * t, motor),
        drag_ev_ps=1070 / 160.2176634 / t,
        ideal_work_ev=1070 * math.tau / 160.2176634,
    )
    if (
        set(src) != set(fixed) | set(calculated) | {"driver_inertia_ev_ps2"}
        or any(src[k] != v for k, v in fixed.items())
        or any(
            not math.isclose(src[k], v, rel_tol=1e-11, abs_tol=1e-12) for k, v in calculated.items()
        )
        or not math.isfinite(src["driver_inertia_ev_ps2"])
        or src["driver_inertia_ev_ps2"] <= 0
    ):
        raise ValueError("Unexpected physics inputs or post-launch values")
    return dict(
        id=i,
        drawing=name,
        position=j,
        direction=sign,
        step=panel,
        dt_ps=dt,
        arm="grid" if selection is None else arm,
        placement=arm if selection is None else selection[name],
        span_A=float(span),
        axial_A=float(axial),
        register=register,
        driver_rad=index * math.tau / 8,
        profile=method,
        windows=count,
        motor_pN_nm=motor,
        brake_pN_nm=2 * motor,
        settings_json=encode(src),
    )


def seat(raw):
    angle, field = raw["angle"], raw["field"]
    if set(raw) != {"angle", "field", "error"}:
        raise ValueError("Unexpected seating data")
    arc = None
    if angle is None:
        if field is not None or raw["error"] not in (
            "No initial collision-free mesh",
            "Initial load is outside the engagement",
            "Unresolved initial load",
        ):
            raise ValueError("Wrong unseated case")
    else:
        if raw["error"] is not None or len(field) != 8:
            raise ValueError("Missing release field")
        arc = [field] * drive.base.seat.SAMPLES
    return angle, field, drive.base.seat.preparation(angle, angle, arc)


def interval(i, index, values, grade):
    """Keep stopped intervals and explicit empty slots after a stop."""
    present = values is not None
    m = values or {}
    paid = None
    if present and m["status"] == "completed":
        paid = m["positive_work_ev"] + max(0.0, -m["delta_energy_ev"])
    return dict(
        id=i,
        window=index + 1,
        measured=present,
        passed=grade["window_passes"][index] if present else None,
        status=m.get("status"),
        elapsed_ps=m.get("elapsed_ps"),
        steps=m.get("steps"),
        driver_turns=m.get("driver_turns"),
        follower_turns=m.get("follower_turns"),
        speed=m.get("throughput"),
        late_speed=m.get("late_throughput"),
        ratio=m.get("ratio_fraction"),
        gap=m.get("min_r_over_sigma"),
        peak_phase_teeth=m.get("peak_phase_teeth"),
        peak_nN=m.get("peak_reaction_nn"),
        brake_eV=m.get("load_work_ev"),
        supply_eV=paid,
        motion_faults=m.get("failures"),
    )


def separate(setup, release, row, moment):
    """Store the motion readings once, separately from the smaller interval records."""
    grade = balance.check(
        row,
        json.loads(setup["settings_json"]),
        seat(release),
        moment,
        setup["profile"],
        setup["windows"],
    )
    small = row
    observations = []
    results = []
    if row is not None and "startup" in row:
        head = row["startup"]
        observations = head["travel"]
        small = dict(row, startup={k: v for k, v in head.items() if k != "travel"})
        results = [x["result"] for x in [head, *row["later"]]]
    i = setup["id"]
    trial = dict(
        id=i,
        passed=grade["ok"],
        first_passed=grade["first"],
        status=grade["stopped"],
        failed_window=grade["first_failure"],
        faults=grade["rejected"],
        steps=grade["steps"],
        credit_eV=grade["work_eV"],
        supply_eV=grade["supply_eV"],
        torque_pN_nm=grade["torque_pN_nm"],
        uniform_eV=grade["uniform_eV"],
        release_json=encode(release),
        record_json=encode(small),
    )
    signal = dict(
        id=i, **{k: [x[j] for x in observations] for j, k in enumerate(readings.READINGS)}
    )
    intervals = [
        interval(i, n, results[n] if n < len(results) else None, grade)
        for n in range(setup["windows"])
    ]
    return trial, signal, intervals, grade


def recover(trial, signal):
    if trial["id"] != signal["id"]:
        raise ValueError("Different motion readings")
    row = json.loads(trial["record_json"])
    parts = [signal[k] for k in readings.READINGS]
    if row is not None and "startup" in row:
        if "travel" in row["startup"] or not parts[0]:
            raise ValueError("Missing or repeated command history")
        row["startup"]["travel"] = [list(v) for v in zip(*parts, strict=True)]
    elif any(parts):
        raise ValueError("Signals without movement")
    return json.loads(trial["release_json"]), row


def ranks(doc):
    for name in drive.NAMES:
        for rank, r in enumerate(doc["rankings"][name], 1):
            span, shift = r["placement_A"]
            yield dict(
                drawing=name,
                placement=r["index"],
                span_A=span,
                axial_A=shift,
                rank=rank,
                selected=rank == 1,
                passing=r["passing"],
                two_way=r["two_way"],
                credit_eV=r["work_eV"],
            )


def pairs(values):
    """For each physical launch, collect both integration grids before scoring it."""
    for name, arm, j, d in product(drive.NAMES, drive.PROFILES, drive.POSITIONS, drive.DIRECTIONS):
        (c, a), (f, b) = [values[name, arm, j, t, d] for t in drive.STEPS]
        ok = a["ok"] and b["ok"]
        work = min(a["work_eV"], b["work_eV"]) if ok else 0.0
        yield dict(
            drawing=name,
            arm=arm,
            position=j,
            direction=d,
            coarse_id=c,
            fine_id=f,
            primary=arm == "chosen" and j % 2 == 1,
            robust=arm != "step",
            passed=ok,
            disagreed=a["ok"] != b["ok"],
            credit_eV=work,
        )


def records(db, split):
    """Join the three launch tables and interval slots in their canonical order."""
    count = {"calibration": 1, "confirmation": 3}[split]
    windows = iter(rows(db, "intervals", split))
    streams = [rows(db, k, split) for k in ("starts", "trials", "signals")]
    for i, (s, t, h) in enumerate(zip(*streams, strict=True)):
        if any(r["id"] != i for r in (s, t, h)):
            raise ValueError("Changed launch order")
        intervals = [next(windows, None) for _ in range(count)]
        if any(r is None or (r["id"], r["window"]) != (i, n) for n, r in enumerate(intervals, 1)):
            raise ValueError("Missing or reordered intervals")
        yield s, t, h, intervals
    if next(windows, None) is not None:
        raise ValueError("Extra intervals")


def replay_stage(db, docs, split, known):
    spec = docs[split]
    chosen = spec["selection"]
    short = split == "calibration"
    selection = None if short else chosen
    keys = drive.layout(SPLIT[split], selection)
    observed = iter(records(db, split))
    data = {}
    matches = 0
    completed = 0
    payload = []
    for key in keys:
        n, arm, j, panel = key
        item = dict(key=list(key), rows={})
        for d in drive.DIRECTIONS:
            v = (*key, d)
            stored = next(observed, None)
            if stored is None:
                raise ValueError("Missing measured trial")
            setup, trial, signal, intervals = stored
            moment = spec["drawings"][n]["moment_Da_A2"]
            i = len(data)
            if setting(i, v, selection, json.loads(setup["settings_json"]), moment) != setup:
                raise ValueError("Launch request changed")
            release, row = recover(trial, signal)
            if item.setdefault("release", release) != release:
                raise ValueError("Seat changed with direction")
            item["rows"][d] = row
            t, h, series, grade = separate(setup, release, row, moment)
            if t != trial or h != signal or series != intervals:
                raise ValueError("Recorded columns disagree with the trajectory")
            completed += sum(x["measured"] for x in series)
            data[v] = i, grade
            prefix = (
                release,
                row
                if row is None or "intervals" in row
                else {k: row[k] for k in ("initial", "startup", "boundary")},
            )
            if short and arm == chosen[n]:
                known[n, j, d] = prefix
            if not short and arm == "chosen" and panel == "5fs" and j in drive.EVEN:
                if prefix != known[n, j, d]:
                    raise ValueError("An extended launch changed its first interval")
                matches += 1
        payload.append(item)
    if (
        next(observed, None) is not None
        or hashlib.sha256(encode(payload).encode()).hexdigest() != spec["payload"]
    ):
        raise ValueError("Original simulation payload changed")
    grades = {k: r[1] for k, r in data.items()}
    if short:
        verdict = drive.select(grades)
        if len(known) != 64 or list(rows(db, "placements", split)) != list(ranks(spec)):
            raise ValueError("Unverified installation choices")
    else:
        mass = {k: r["mass_mDa"] for k, r in spec["drawings"].items()}
        verdict = drive.compare(grades, mass)
        if matches != 64 or list(rows(db, "matched", split)) != list(pairs(data)):
            raise ValueError("Unmatched short or fine starts")
    if any(spec[k] != v for k, v in verdict.items()):
        raise ValueError("Replayed scores differ from the original report")
    return dict(
        attempts=len(data),
        steps=verdict["steps"],
        measured_intervals=completed,
        passed=sum(g["ok"] for g in grades.values()),
        matched=matches,
    )


def replay(db):
    docs = plans(db)
    shapes = library(db)
    known = {}
    results = {s: replay_stage(db, docs, s, known) for s in SPLIT}
    return dict(
        atoms=sum(len(row.z) for row in shapes.values()),
        replay=results,
        selection=docs["calibration"]["selection"],
        decision=docs["confirmation"]["decision"],
    )
