"""Pair startup commands with the signed travel and brake work measured under them."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import product

import numpy as np

from . import angle_tolerance as tolerance
from . import held_peaks as peaks
from . import load_tables as joined
from . import sparse_feedback as slow

fb = slow.fb
motion = fb.motion
NAME = "startup-readings"
ROOT = joined.tables.DEFAULT / NAME
CALIBRATION = tuple(
    (fb.TRAIN[0], j, fb.TRAIN[2], side)
    for j, side in ((0, fb.COLD[1]), (0, fb.COLD[0]), (2, fb.COLD[0]))
)
PRACTICE = tuple(
    (n, j, h, d)
    for j, n, d, h in product(range(motion.POSITIONS), fb.NAMES, fb.COLD, motion.PANELS)
)
KEYS = {"calibration": CALIBRATION, "practice": PRACTICE}
PROFILES = {"calibration": ("step", "live", "frozen"), "practice": (*fb.PROFILES, *slow.PROFILES)}
SHAPES = {
    "S8": peaks.SHAPES["S8"],
    "both-33": (10139, "4af814394c0d5a76404a14e34c2e6c79a5eac211f5cd8f2ad99445cfebcc8490"),
    fb.PRIMARY: peaks.SHAPES[fb.PRIMARY],
    "free-92": (10421, "d820cd5076182e42c555852e9fc294f83c49ec96cef0ed58ea22b34562fa9faa"),
    "ring-94": peaks.SHAPES["ring-94"],
}
PLANS = dict(
    fast="rules-startup-feedback",
    sparse="rules-sparse-feedback",
    seats="start-angle-plan",
    signal="startup-signal",
    original="startup-feedback",
    result="sparse-feedback",
)
READINGS = ("driver_ratio", "follower_ratio", "gain", "forward_rad", "backward_rad")


def sizes():
    runs = {p: len(keys) * len(PROFILES[p]) for p, keys in KEYS.items()}
    return dict(
        rotors=dict(geometry=len(SHAPES)),
        plans=dict(settings=len(PLANS)),
        starts={p: len(keys) for p, keys in KEYS.items()},
        reference=dict(practice=len(fb.NAMES) * len(motion.PANELS) * 128),
        launches=runs,
        readings=runs,
    )


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Need the startup readings manifest")
    db = joined.Snapshot(root, sha256=sha256)
    if db.counts != sizes():
        raise ValueError("Incomplete controllers or measurements")
    return db


def rotor(row):
    """Bind one local-frame rotor to its measured atomic and bond order."""
    key = row["id"]
    if key in peaks.SHAPES:
        return peaks.rotor(row)
    if key not in SHAPES:
        raise ValueError("Unknown rotor")
    z, x = peaks.gear_states.numbers_and_positions(row)
    edges = np.asarray(row["bond_index"])
    hub = (z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)
    expected, pin = SHAPES[key]
    if (
        len(z) != expected
        or row["teeth"] != 16
        or edges.ndim != 2
        or edges.shape[1] != 2
        or edges.dtype.kind not in "iu"
        or not len(edges)
        or edges.min() < 0
        or edges.max() >= len(z)
        or row["anchors"] != np.flatnonzero(hub).tolist()
    ):
        raise ValueError("Different atom order or hubs")
    sig = hashlib.sha256()
    for val, dtype in ((z, "<i2"), (x, "<f8"), (edges, "<i8")):
        sig.update(np.ascontiguousarray(val, dtype=dtype).tobytes())
    if not row["geometry_sha256"] == sig.hexdigest() == pin:
        raise ValueError("Different geometry")
    return peaks.loaded_gears.Body(z, x, edges, hub)


def library(db):
    ans = {}
    for name, row in zip(SHAPES, joined.rows(db, "rotors", "geometry"), strict=True):
        if row["id"] != name:
            raise ValueError("Rotor key changed")
        ans[name] = rotor(row)
    return ans


def start(i, key, source, phase):
    name, j, h, d = key
    a, b, c = motion.indices(j)
    dt = {"5fs": 0.005, "1.25fs": 0.00125}[h]
    sign = -1 if d == fb.COLD[1] else 1
    if (
        name not in fb.start.NAMES
        or d not in fb.COLD
        or phase != source["initial_phase_teeth"]
        or source["clock"] != c
        or source["dt_ps"] != dt
        or source["request"]["start"] != a
        or source["torque_pn_nm"] != sign * fb.MOTOR
        or source["request"]["loads"] != [sign * fb.LOAD]
        or source["span_angstrom"] != 81.5
        or source["axial_angstrom"] != -5.75
        or source["requested_steps"] * dt != fb.DURATION
        or source["gain"] != 1.0
        or source["request"]["scale"] != 1.0
        or source["ratio"] != 0.5
        or not source["cold"]
        or not all(
            math.isfinite(v) and v > 0
            for v in (
                source["driver_inertia_ev_ps2"],
                source["follower_inertia_ev_ps2"],
                source["drag_ev_ps"],
            )
        )
    ):
        raise ValueError("Changed original launch")
    fb.close(source["target_driver_rad_ps"], sign * 2 * math.tau / fb.DURATION)
    config = {k: v for k, v in source.items() if k not in tolerance.METRICS}
    return dict(
        start=i,
        drawing=name,
        position=j,
        step=h,
        direction=d,
        driver_index=a,
        mount=b,
        register=c,
        dt_ps=dt,
        driver_rad=a * math.tau / 8,
        follower_rad=math.pi + math.pi / 8 * (c + 0.5) + math.pi / 8 * phase,
        phase_teeth=phase,
        driver_target_rad_ps=source["target_driver_rad_ps"],
        motor_pN_nm=sign * fb.MOTOR,
        brake_pN_nm=sign * fb.LOAD,
        settings_json=encode(config),
    )


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True)


def starts(db, split="practice"):
    for i, (key, row) in enumerate(zip(KEYS[split], joined.rows(db, "starts", split), strict=True)):
        settings = json.loads(row["settings_json"])
        if row != start(i, key, settings, row["phase_teeth"]):
            raise ValueError("Different start record")
        yield row


def assembly(shapes, row):
    """Coordinates in angstrom, with the driver indexed and the follower at rest."""
    return peaks.place(shapes, row)


def schedule(profile):
    if profile in slow.PROFILES:
        return slow.width(profile)
    if profile in fb.PROFILES:
        return 1
    raise ValueError("Unknown motor")


def decisions(record):
    """Expose causal speed inputs and the observed target, never travel or later readings.

    Omit time zero, when the pair is at rest. With a one-period delay
    the first update uses those known zero velocities.
    """
    name = record["profile"]
    period = schedule(name)
    if name not in (*slow.LIVE, "live", "delayed12", "driver12"):
        return
    lag = period if name == "delayed12" else 0
    for t in range(period, min(fb.SAMPLES, len(record["gain"])), period):
        k = t - lag
        yield dict(
            time_ps=t * fb.INTERVAL,
            read_ps=k * fb.INTERVAL,
            driver=record["driver_ratio"][k],
            follower=None if name == "driver12" else record["follower_ratio"][k],
            target=record["gain"][t] / fb.CAP,
        )


def intervals(record):
    """Audit every half ps through cutoff. The last row can span the remaining drive."""
    dt, n = record["dt_ps"], record["steps"]
    sign = record["motor_pN_nm"] / fb.MOTOR
    streams = (record[k] for k in READINGS)
    for (u, v), (a, b, g, dx, back) in zip(
        fb.blocks(dt, n), zip(*streams, strict=True), strict=True
    ):
        motor = sign * fb.MOTOR * g / fb.CAP
        yield dict(
            time_ps=u * dt,
            duration_ps=(v - u) * dt,
            driver=a,
            follower=b,
            motor_pN_nm=motor,
            impulse_pN_nm_ps=abs(motor) * (v - u) * dt,
            advance_rad=dx - back,
            net_eV=abs(motor) * (dx - back) / fb.EV,
            positive_eV=abs(motor) * dx / fb.EV,
        )


def pack(index, setup, profile, row, signal):
    """Regrade one measurement and split scalar outcomes from the command history."""
    source = json.loads(setup["settings_json"])
    result = row["result"]
    if set(result) != tolerance.METRICS:
        raise ValueError("Changed launch metric names")
    judge = fb if profile in fb.PROFILES else slow
    score = judge.check(profile, source, row, signal)
    fields = dict(
        id=index,
        start=setup["start"],
        drawing=setup["drawing"],
        position=setup["position"],
        direction=setup["direction"],
        step=setup["step"],
        profile=profile,
        dt_ps=setup["dt_ps"],
        motor_pN_nm=setup["motor_pN_nm"],
        steps=result["steps"],
        trace_sha256=row["trace"],
    )
    parts = zip(*row["travel"], strict=True)
    trace = dict(**fields, **{k: list(col) for k, col in zip(READINGS, parts, strict=True)})
    others = {k: v for k, v in row.items() if k != "travel"}
    item = dict(
        **fields,
        ok=score["ok"],
        blocked=score["blocked"],
        status=result["status"],
        failures=score["rejected"],
        supply_eV=score["supply_eV"],
        input_eV=result["positive_work_ev"],
        net_eV=result["net_work_ev"],
        brake_eV=result["load_work_ev"],
        delivery=result["delivery_fraction"],
        elapsed_ps=result["elapsed_ps"],
        mean_torque_pN_nm=score["mean_torque_pN_nm"],
        impulse_pN_nm_ps=row["impulse_pN_nm_ps"],
        peak_nN=result["peak_reaction_nn"],
        peak_ps=row["peak"]["time_ps"],
        phase_teeth=result["peak_phase_teeth"],
        gap_ratio=result["min_r_over_sigma"],
        intervals=len(trace["gain"]),
        decisions=sum(1 for _ in decisions(trace)),
        metrics_json=encode(others),
    )
    return item, trace, score


def recover(index, setup, launch, trace, signal):
    data = json.loads(launch["metrics_json"])
    if "travel" in data:
        raise ValueError("Unexpected travel in scalar report")
    data["travel"] = [list(vals) for vals in zip(*(trace[k] for k in READINGS), strict=True)]
    i, t, score = pack(index, setup, launch["profile"], data, signal)
    if i != launch or t != trace:
        raise ValueError("Different controller, release or readings")
    totals = list(intervals(trace))
    for k in ("net_eV", "positive_eV", "impulse_pN_nm_ps"):
        fb.close(math.fsum(r[k] for r in totals), launch["input_eV" if k == "positive_eV" else k])
    fb.close(math.fsum(r["duration_ps"] for r in totals), launch["elapsed_ps"])
    return data, score


def paired(db, split="practice"):
    """Read a sample without requiring plans, drawings or the reference table."""
    for i, ((idx, profile), launch, history) in enumerate(
        zip(
            product(range(len(KEYS[split])), PROFILES[split]),
            joined.rows(db, "launches", split),
            joined.rows(db, "readings", split),
            strict=True,
        )
    ):
        expected = (i, idx, profile, *KEYS[split][idx])
        for row in (launch, history):
            if (
                tuple(
                    row[k]
                    for k in ("id", "start", "profile", "drawing", "position", "step", "direction")
                )
                != expected
            ):
                raise ValueError("Changed order or profile")
        if launch["trace_sha256"] != history["trace_sha256"]:
            raise ValueError("Different trace")
        yield launch, history


def reference_rows(previous):
    for n, h in product(fb.NAMES, motion.PANELS):
        for (j, drive, side), grade in sorted(previous[n][h].items()):
            yield dict(
                drawing=n,
                step=h,
                position=j,
                drive=drive,
                direction=side,
                ok=grade["ok"],
                mean_torque_pN_nm=grade["mean_torque_pN_nm"],
                grade_json=encode(grade),
            )


def reference(db):
    result = {n: {h: {} for h in motion.PANELS} for n in fb.NAMES}
    for r in joined.rows(db, "reference", "practice"):
        table = result[r["drawing"]][r["step"]]
        k = r["position"], r["drive"], r["direction"]
        score = json.loads(r["grade_json"])
        if (
            k in table
            or r["ok"] != score["ok"]
            or r["mean_torque_pN_nm"] != score["mean_torque_pN_nm"]
        ):
            raise ValueError("Invalid reference grade")
        table[k] = score
    for rows in result.values():
        fb.grid.launches.matched(rows)
    return result


def evaluate(earlier, recorded, scored, protocol, expected):
    active = list(protocol.PROFILES)
    if protocol is slow:
        active = ["step", "live", *active]
    grades = {}
    diagnostics = {}
    for n in fb.NAMES:
        methods = {k: {h: {} for h in motion.PANELS} for k in active}
        piles = {h: [] for h in motion.PANELS}
        for key in PRACTICE:
            if key[0] != n:
                continue
            _, j, h, d = key
            piles[h].append({p: recorded[key][p] for p in active})
            for p in active:
                methods[p][h][j, "torque", d] = scored[key][p]
        grades[n] = protocol.grade(earlier[n], methods)
        diagnostics[n] = {h: protocol.diagnostics(rows) for h, rows in piles.items()}
    steps = sum(recorded[k][p]["result"]["steps"] for k in PRACTICE for p in protocol.PROFILES)
    if (
        encode(grades) != encode(expected["grades"])
        or encode(diagnostics) != encode(expected["diagnostics"])
        or steps != expected["steps"]
        or not expected["attempts"] == expected["repeated"] == protocol.ATTEMPTS
    ):
        raise ValueError("Published motor comparison changed")
    return grades


def recording(db):
    """Return only the command trace from the designated calibration launch."""
    docs, pins = joined.documents(db, PLANS)
    if (
        pins["sparse"] != slow.PIN
        or docs["sparse"]["sources"]["reports/startup-signal.json"] != pins["signal"]
        or docs["signal"]["training"] != list(fb.TRAIN)
    ):
        raise ValueError("Different reference recording")
    return fb.fixed("frozen", docs["signal"]["commands"])


def replay(db):
    docs, pins = joined.documents(db, PLANS)
    parts = library(db)
    if (
        pins["fast"] != fb.PIN
        or pins["sparse"] != slow.PIN
        or docs["result"]["source"] != pins["original"]
        or docs["sparse"]["sources"]["reports/startup-signal.json"] != pins["signal"]
        or docs["signal"]["training"] != list(fb.TRAIN)
    ):
        raise ValueError("Different plans or calibration")
    fb.validate(docs["fast"])
    slow.validate(docs["sparse"])
    signal = docs["signal"]["commands"]
    fb.fixed("frozen", signal)
    earlier = reference(db)
    raw, scored = {}, {}
    counts = {}
    for split, keys in KEYS.items():
        setups = list(starts(db, split))
        for key, setup in zip(keys, setups, strict=True):
            n, j, _, _ = key
            plan = docs["seats"]
            part = plan["drawings"][n]
            if (
                part["driver"] != SHAPES["S8"][1]
                or part["follower"] != SHAPES[n][1]
                or setup["phase_teeth"] != plan["scans"][n][j]["equilibria"][0]
            ):
                raise ValueError("Different contact or initial geometry")
        totals = dict(launches=0, passed=0, steps=0, intervals=0, decisions=0)
        for i, (trial, readings) in enumerate(paired(db, split)):
            start_id = trial["start"]
            key = keys[start_id]
            profile = trial["profile"]
            row, grade = recover(i, setups[start_id], trial, readings, signal)
            if profile in raw.setdefault(key, {}):
                raise ValueError("Duplicate run")
            raw[key][profile] = row
            scored.setdefault(key, {})[profile] = grade
            if profile != "step" and any(
                row["peak"][k] != raw[key]["step"]["peak"][k] for k in ("initial_eV", "initial_gap")
            ):
                raise ValueError("Different initial contact")
            totals["launches"] += 1
            totals["passed"] += int(trial["ok"])
            for field in ("steps", "intervals", "decisions"):
                totals[field] += trial[field]
        counts[split] = totals
    for key, item in zip(CALIBRATION, docs["signal"]["groups"], strict=True):
        if item["key"] != list(key) or item["rows"] != raw[key]:
            raise ValueError("Changed development trace")
    dev = raw[fb.TRAIN]
    if dev["frozen"] != dev["live"] or signal != [x[2] for x in dev["live"]["travel"][:-1]]:
        raise ValueError("Changed fixed command")
    evaluate(earlier, raw, scored, fb, docs["original"])
    measured = evaluate(earlier, raw, scored, slow, docs["result"])
    return dict(
        measured=counts,
        atoms=sum(len(r.z) for r in parts.values()),
        keep={n: q["complete_intervals_ps"] for n, q in measured.items()},
    )
