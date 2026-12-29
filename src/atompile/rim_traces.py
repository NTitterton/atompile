"""Read one rim trajectory or check a complete set of matched torque steps.

Time series contain only scalar samples. An atomic state is available at the
end of each completed branch. Velocities and positions have the drawing order.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from . import gear_states, warm_rim
from .shim_results import rows

LOADS = {"heat": 0, "zero": 0, "positive": 1000, "negative": -1000}
MASS = 1.66053906892e-27 * 1e4 / 1.602176634e-19
COLUMNS = warm_rim.COLUMNS


def order(job):
    if job["seed"]:
        yield "heat"
    yield from warm_rim.BRANCHES


def key(row):
    return row["case"], row["branch"]


def unpack(job, branch, series, cfg):
    """Restore one recorded branch. Verify all derived columns against raw samples."""
    name = branch["branch"]
    expected = (job["id"], name)
    if (
        name not in set(order(job))
        or key(branch) != expected
        or branch["gear"] != job["gear"]
        or branch["seed"] != job["seed"]
        or branch["step_fs"] != job["step_fs"]
    ):
        raise ValueError("Different branch identity")
    data = []
    for i, row in enumerate(series):
        if (
            key(row) != expected
            or row["index"] != i
            or row["time_fs"] != i * cfg["sample_fs"]
            or row["reading"] != (name != "heat" and row["time_fs"] > cfg["read_after_fs"])
        ):
            raise ValueError("Different readout time")
        data.append([row[k] for k in COLUMNS])
    if not data or len(data) != branch["count"]:
        raise ValueError("Missing samples")
    # No energy, sign or work column is part of the public observation interface.
    record = {
        k: branch[k]
        for k in (
            "case",
            "branch",
            "load_pN_nm",
            "steps",
            "start",
            "initial_state",
            "end",
            "endpoint",
        )
    }
    reason = branch["failure"]
    if (branch["failed_step"] is None) != (reason is None):
        raise ValueError("Incomplete stop record")
    record["stop"] = None if reason is None else dict(step=branch["failed_step"], reason=reason)
    record["samples"] = data
    steps = warm_rim.parse(record, cfg, job, name, LOADS[name])
    if steps != branch["completed"] or (
        name != "heat" and warm_rim.reading(record, cfg) != branch["readout_mdeg"]
    ):
        raise ValueError("Different completed motion or derived readout")
    if name == "heat" and branch["readout_mdeg"] is not None:
        raise ValueError("Heat is not a measurement")
    return record


def collect(cfg, plan, branches, samples):
    """Return the original 33 cases in schedule order, including early stops."""
    stack = iter(branches)
    groups = groupby(samples, key=key)
    cases = []
    for job in plan["cases"]:
        arms = {}
        for name in order(job):
            if name != "heat" and "heat" in arms and arms["heat"]["stop"] is not None:
                break
            row = next(stack, None)
            label, subset = next(groups, (None, None))
            if row is None or label != (job["id"], name) or key(row) != label:
                raise ValueError("Missing branch or changed branch order")
            arms[name] = unpack(job, row, subset, cfg)
        case = dict(job=job, arms=arms)
        warm_rim.one_case(cfg, job, plan["fixtures"][job["stream"]], case)
        cases.append(case)
    if next(stack, None) is not None or next(groups, None) is not None:
        raise ValueError("Unexpected branch")
    return cases


def cases(db, cfg, plan):
    return collect(cfg, plan, rows(db, "branches", "transient"), rows(db, "samples", "transient"))


@dataclass(frozen=True)
class Observation:
    """A single recorded angle trace. No temperature history, load, seed or paired run."""

    times_fs: tuple[int, ...]
    angles_mdeg: tuple[float, ...]


def observe(arm, cfg):
    if arm["stop"] is not None or arm["branch"] == "heat":
        raise ValueError("Use one completed motion after preparation")
    angle0 = arm["samples"][0][0]
    step = cfg["sample_fs"]
    y = tuple(warm_rim.MDEG * (s[0] - angle0) for s in arm["samples"])
    t = tuple(range(0, cfg["hold_fs"] + 1, step))
    if len(y) != len(t) or not all(map(math.isfinite, y)):
        raise ValueError("Incorrect observation length or scale")
    return Observation(t, y)


def direction(data):
    """Guess the sign of the torque from the last 400 fs. A tie gives no credit."""
    tail = [v for t, v in zip(data.times_fs, data.angles_mdeg, strict=True) if 1100 < t <= 1500]
    if len(tail) != 40:
        raise ValueError("Expected the complete 40-sample window")
    signal = math.fsum(tail)
    return int(signal > 0) - int(signal < 0)


def assess(records, predict=direction):
    """Evaluate a stateless callback on one trace at a time.

    This is practice, with all answers available. Failed trials stay in
    the denominator. The zero arm and all refinement cases are excluded.
    """
    cfg, plan, cases = records
    result = {}
    for gear in plan["fixtures"]:
        name = gear["name"]
        hits = {}
        for case in cases:
            job = case["job"]
            if job["gear"] != name or not job["seed"] or job["step_fs"] != cfg["step_fs"]:
                continue
            if job["seed"] in hits or job["seed"] not in cfg["seeds"]:
                raise ValueError("Duplicate or unknown preparation")
            score = 0
            for arm, sign in (("positive", 1), ("negative", -1)):
                r = case["arms"].get(arm)
                if r is not None and r["stop"] is None:
                    guess = predict(observe(r, cfg))
                    if type(guess) is not int or guess not in (-1, 0, 1):
                        raise ValueError("Return the integer sign, or zero to abstain")
                    score += int(guess == sign)
            hits[job["seed"]] = score
        if set(hits) != set(cfg["seeds"]):
            raise ValueError("Missing preparation")
        result[name] = dict(
            directions=2 * len(hits),
            correct=sum(hits.values()),
            preparations=len(hits),
            both=sum(n == 2 for n in hits.values()),
        )
    return result


def momentary(row, arm, gear, baseline):
    """Resolve a final point without the integrator or potential library.

    Recompute the kinetic energy from all Cartesian velocities. Independently
    check the shell angle against a least squares rotation of the relaxed rim.
    """
    if arm["stop"] is not None or key(row) != key(arm) or row["state_sha256"] != arm["endpoint"]:
        raise ValueError("Wrong terminal branch")
    z, x = gear_states.numbers_and_positions(gear)
    packed = np.column_stack(
        [
            np.asarray(row[k], dtype="<f8")
            for k in ("positions_angstrom", "velocities_A_ps", "forces_eV_A")
        ]
    ).astype("<f8", copy=False)
    if (
        packed.shape != (len(z), 9)
        or not np.isfinite(packed).all()
        or hashlib.sha256(packed.tobytes()).hexdigest() != arm["endpoint"]
        or baseline.shape != (len(z), 6)
        or not np.isfinite(baseline).all()
    ):
        raise ValueError("Incorrect terminal state")
    y, v, f = np.split(packed, 3, axis=1)
    radius = np.hypot(x[:, 0], x[:, 1])
    hub, rim = radius <= 10, radius >= 40
    free = ~(hub | rim)
    a = baseline[rim, :3]
    b = y[rim]
    if not (hub.any() and rim.any() and free.any()) or (
        not np.array_equal(y[hub], x[hub])
        or not np.array_equal(baseline[hub, :3], x[hub])
        or v[hub].any()
    ):
        raise ValueError("Changed support")
    angle, rate, _, kinetic, torque, *_, shift = arm["samples"][-1]
    rot = math.atan2(float(np.cross(a, b)[:, 2].sum()), float((a[:, :2] * b[:, :2]).sum()))
    gear_states.close(rot, angle, 1e-10)
    c, s = math.cos(angle), math.sin(angle)
    target = np.column_stack((c * a[:, 0] - s * a[:, 1], s * a[:, 0] + c * a[:, 1], a[:, 2]))
    if (
        np.max(np.abs(b - target)) > 1e-10
        or np.max(np.abs(v[rim] - np.cross([0, 0, rate], b))) > 1e-10
    ):
        raise ValueError("Wrong rigid rim kinematics")
    mass = MASS * np.where(z == 6, 12.011, 1.008)
    gear_states.close(float(0.5 * np.sum(mass[:, None] * v**2)), kinetic, 1e-9)
    gear_states.close(float(np.cross(b, f[rim])[:, 2].sum()), torque, 1e-8)
    gear_states.close(float(np.linalg.norm(y - baseline[:, :3], axis=1).max()), shift, 1e-10)
    end = np.r_[y[free].ravel(), angle, v[free].ravel(), rate].astype("<f8", copy=False)
    if hashlib.sha256(end.tobytes()).hexdigest() != arm["end"]:
        raise ValueError("Different final generalized coordinates")
    return packed
