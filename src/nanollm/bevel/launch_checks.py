"""Independent Cartesian, rotational and energy checks on flexible bevel launches."""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from . import dynamics as d
from . import elastic, geometry, launch


def same(actual, expected, tol, label):
    if not np.allclose(actual, expected, rtol=1e-11, atol=tol, equal_nan=False):
        raise ValueError(f"Inconsistent {label}")


def hash_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        data = np.ascontiguousarray(a, dtype="<f8")
        if not np.isfinite(data).all():
            raise ValueError("Non-finite array")
        h.update(np.array([len(data.shape), *data.shape], dtype="<i8").tobytes())
        h.update(data.tobytes())
    return h.hexdigest()


def readouts(system, s):
    """Rebuild observables with cross products and a separate rotation library."""
    body = geometry.assembly()
    if s.angle.shape != (2,) or s.rate.shape != (2,):
        raise ValueError("Expected two shaft coordinates")
    for v in (s.x, s.v, s.f):
        elastic.check_xyz(v)
    anchors = system.anchors
    if not np.array_equal(s.x[anchors], system.origin[anchors]) or s.v[anchors].any():
        raise ValueError("Tube anchors moved")
    observed = dict()
    for p, end, name, angle, w in zip(
        (body.drive, body.output), system.ends, ("drive", "output"), s.angle, s.rate, strict=True
    ):
        q = end.ids
        a = p.axis
        c = end.center
        r = Rotation.from_rotvec(angle * a).apply(system.origin[q] - c)
        same(s.x[q], r + c, 5e-12, "end position")
        same(s.v[q], np.cross(w * a, r), 5e-12, "end velocity")
        observed[name + "_torque_ev"] = float(np.cross(s.x[q] - c, s.f[q]).sum(axis=0) @ a)
        q = end.rim
        m = system.mass[q]
        r = s.x[q] - c
        z = system.origin[q] - c
        sine = m @ (np.cross(z, r) @ a)
        cosine = m @ ((z * r).sum(axis=1) - (z @ a) * (r @ a))
        momentum = m @ (np.cross(r, s.v[q]) @ a)
        inertia = m @ (np.cross(r, a) ** 2).sum(axis=1)
        observed[name + "_rim_rad"] = float(np.arctan2(sine, cosine))
        observed[name + "_rim_rad_ps"] = float(momentum / inertia)
    f = np.array([s.f[body.chunks == k].sum(0) for k in range(4)])
    observed.update(
        time_ps=system.dt * s.step,
        drive_rad=s.angle[0],
        output_rad=s.angle[1],
        drive_rad_ps=s.rate[0],
        output_rad_ps=s.rate[1],
        potential_ev=s.potential,
        kinetic_ev=float(0.5 * system.mass @ (s.v * s.v).sum(axis=1)),
        input_ev=s.net,
        positive_ev=s.positive,
        bath_ev=s.bath,
        load_ev=s.load,
        command_ev=s.command,
        mesh_nn=float(d.NN * np.linalg.norm(f[0] + f[3])),
        imbalance_nn=float(d.NN * np.linalg.norm(f.sum(0))),
    )
    observed["residual_ev"] = (
        s.initial + s.net + s.bath - s.load - s.potential - observed["kinetic_ev"]
    )
    return np.array([observed[name] for name in launch.COLUMNS])


def check_start(system, s, expected):
    if (
        s.step != 0
        or s.bath
        or s.positive
        or s.load
        or s.net
        or s.angle.any()
        or not np.array_equal(s.x, expected.x)
        or not np.array_equal(s.f, expected.f)
    ):
        raise ValueError("Unexpected initial state")
    same(s.v, expected.v, 5e-13, "starting velocity")
    same(s.rate, expected.rate, 1e-14, "starting rate")
    same([s.potential, s.initial], [expected.potential, expected.initial], 1e-9, "initial energy")
    same(s.command, expected.command, 1e-13, "initial command")
    same(readouts(system, s)[11], 0, 1e-9, "initial work")


def check_state(system, state, trace, *, design=None):
    if not len(trace) or trace.shape != (len(trace), len(launch.COLUMNS)):
        raise ValueError("Missing sample")
    same(trace[-1], readouts(system, state), 1e-8, "saved measurements")
    result = dict(checksum=hash_arrays(state.x, state.v, state.f, trace))
    if design is not None:
        links = elastic.inspect(state.x, 0.62)
        react = elastic.reaction(state.x, state.f, design, links)
        result.update(
            exclusions=links["excluded"],
            lost=links["edges"]["lost"],
            inter_piece=links["edges"]["inter_piece"],
            extra_hh=links["edges"]["extra_hh"],
            extra_other=links["edges"]["extra_other"],
            inner_extra=links["edges"]["inner_extra"],
            opposite_gap=links["opposite_gap"],
            min_ratio=min(r["ratio"] for r in links["links"].values()),
            mesh_ratio=links["links"]["mesh"]["ratio"],
            max_pair_error_nn=max(react["lj_error_nn"].values()),
        )
    return result


def trace_columns(trace):
    a = np.asarray(trace)
    if a.shape != (len(a), len(launch.COLUMNS)) or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid trajectory")
    return dict(zip(launch.COLUMNS, a.T, strict=True))


def check_trace(system, trace, heat):
    r = trace_columns(trace)
    dt = system.dt
    same(r["time_ps"], dt * np.arange(len(trace)), 1e-12, "sample times")
    stored = r["potential_ev"] + r["kinetic_ev"]
    if np.any(r["kinetic_ev"] < 0) or np.any(r["mesh_nn"] < 0):
        raise ValueError("Negative kinetic energy or force magnitude")
    residual = (r["input_ev"] + r["bath_ev"] - r["load_ev"]) - (stored - stored[0])
    same(r["residual_ev"], residual, 1e-9, "energy ledger")
    if heat:
        for k in (
            "drive_rad",
            "output_rad",
            "drive_rad_ps",
            "output_rad_ps",
            "input_ev",
            "positive_ev",
            "load_ev",
            "command_ev",
        ):
            same(r[k], 0.0, 0.0, "stationary preparation")
        return
    same(r["bath_ev"], 0.0, 0.0, "isolated motion")
    a, b = system.inertia
    q = system.trial
    cmd = system.drive
    index = np.arange(len(trace)) // system.stride * system.stride
    delta = 1 - r["drive_rad_ps"][index] / q.omega
    torque = q.load / d.TORQUE * np.clip(cmd.bias + cmd.gain * delta, 0, cmd.limit)
    same(r["command_ev"], torque, 1e-11, "torque command")
    power = torque[:-1] * np.diff(r["drive_rad"])
    same(r["input_ev"][1:], np.cumsum(power), 1e-9, "input work")
    same(r["positive_ev"][1:], np.cumsum(np.maximum(power, 0)), 1e-9, "positive work")
    # Position and momentum updates in velocity Verlet using stored moments.
    f = r["drive_torque_ev"]
    exact = (torque[:-1] + (f[:-1] + f[1:]) / 2) * dt
    same(a * np.diff(r["drive_rad_ps"]), exact, 1e-10, "drive impulse")
    speed = r["drive_rad_ps"][:-1] + (torque[:-1] + f[:-1]) * (dt / (2 * a))
    same(np.diff(r["drive_rad"]), dt * speed, 1e-12, "drive travel")
    g = r["output_torque_ev"]
    before = r["output_rad_ps"][:-1] + dt / (2 * b) * g[:-1]
    after = r["output_rad_ps"][1:] - dt / (2 * b) * g[1:]
    drag = abs(q.load / q.omega) / d.TORQUE
    same(after, before * np.exp(-dt * drag / b), 1e-12, "viscous speed")
    same(np.diff(r["output_rad"]), (before + after) * (dt / 2), 1e-12, "output travel")
    same(r["load_ev"][1:], np.cumsum(0.5 * b * (before**2 - after**2)), 1e-9, "absorbed work")
    if np.any(np.diff(r["load_ev"]) < 0):
        raise ValueError("Negative dissipated energy")
