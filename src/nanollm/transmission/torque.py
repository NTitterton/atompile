"""A fixed torque source turns a pair of massive gears against a viscous load."""

from __future__ import annotations

import ctypes
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import packing
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

COLUMNS = (
    "time_ps",
    "driver_rad",
    "follower_rad",
    "driver_rad_ps",
    "follower_rad_ps",
    "load_work_ev",
    "contact_energy_ev",
    "fx_ev_a",
    "fy_ev_a",
    "fz_ev_a",
    "driver_contact_torque_ev",
    "follower_contact_torque_ev",
    "min_r_over_sigma",
    "phase_teeth",
)
LIBRARY = Path(__file__).with_name("_torque.so")


@lru_cache(maxsize=1)
def integrator():
    f = ctypes.CDLL(str(LIBRARY)).torque_pair
    mat = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, mat, ctypes.c_int, mat, vec, ctypes.c_int, mat]
    f.restype = ctypes.c_int
    return f


def integrate(mesh, params, steps, *, reference=False):
    """Use either the neighbor-list kernel or direct evaluation at each time step."""
    p = np.ascontiguousarray(params, dtype=np.float64)
    if p.shape != (14,) or not 1 <= steps <= 2_000_000 or not np.isfinite(p).all():
        raise ValueError("Invalid torque integration parameters")
    trace = np.empty((steps + 1, len(COLUMNS)))
    if not reference:
        a, b = packing(mesh.driver.atoms), packing(mesh.follower.atoms)
        count = integrator()(len(a), a, len(b), b, p, steps, trace)
        if not 1 <= count <= steps + 1:
            raise ValueError("Torque integration failed")
        return trace[:count]
    span, axial, scale, pa, pb, bias, phase, dt, ia, ib, decay, torque, u, v = p
    x, y = 0.0, bias + pb * phase
    load = ta = tb = 0.0
    for i in range(steps + 1):
        if i:
            u += (torque + ta) * dt / (2 * ia)
            v += tb * dt / (2 * ib)
            x += u * dt
            y += v * dt * (1 + decay) / 2
            load += ib * (v * v - (v * decay) ** 2) / 2
            v *= decay
        e, fx, fy, fz, ta, tb, _, gap = mesh.contacts([x, y, span, axial], scale=scale)
        if i:
            u += (torque + ta) * dt / (2 * ia)
            v += tb * dt / (2 * ib)
        offset = x / pa + (y - bias) / pb
        trace[i] = (i * dt, x, y, u, v, load, e, fx, fy, fz, ta, tb, gap, offset)
        if gap < 0.62 or abs(offset) > 0.45:
            return trace[: i + 1]
    return trace


def metrics(trace, config):
    """Measure throughput on actual motion. Net torque work includes backward travel."""
    if (
        trace.ndim != 2
        or trace.shape[1] != len(COLUMNS)
        or not len(trace)
        or not np.isfinite(trace).all()
    ):
        raise ValueError("Invalid torque trace")
    t, x, y, u, v, load, e, fx, fy, fz, ta, tb, gap, phase = trace.T
    n = len(t) - 1
    status = "slipped" if abs(phase[-1]) > 0.45 else "collision" if gap[-1] < 0.62 else "completed"
    if (
        n > config["requested_steps"]
        or status == "completed"
        and n != config["requested_steps"]
        or load[0] != 0
        or np.any(np.diff(load) < 0)
        or not np.allclose(t, np.arange(n + 1) * config["dt_ps"], atol=1e-10, rtol=0)
    ):
        raise ValueError("Truncated or inconsistent torque trace")
    target = config["target_driver_rad_ps"]
    ratio = config["ratio"]
    ideal = -target * ratio
    motor = config["torque_pn_nm"] / EV_TO_PN_NM
    kin_a = config["driver_inertia_ev_ps2"] * (u[-1] ** 2 - u[0] ** 2) / 2
    kin_b = config["follower_inertia_ev_ps2"] * (v[-1] ** 2 - v[0] ** 2) / 2
    change = float(kin_a + kin_b + e[-1] - e[0])
    supplied = float(motor * (x[-1] - x[0]))
    positive = float(np.maximum(motor * np.diff(x), 0).sum())
    delivered = float(load[-1])
    residual = supplied - delivered - change
    error = abs(residual) / max(1e-8, positive, delivered, abs(change))
    cost = positive + max(0.0, -change)
    fraction = delivered / cost if cost > 1e-10 and status == "completed" else None
    balance = error <= 0.005 and fraction is not None and fraction <= 1 + 2 * error + 1e-8
    progress = float((x[-1] - x[0]) * ratio)
    measured = float((y[0] - y[-1]) / progress) if abs(progress) > 1e-9 else None
    speed = float((y[-1] - y[0]) / (t[-1] * ideal)) if n else None
    mid = n // 2
    late = float((y[-1] - y[mid]) / ((t[-1] - t[mid]) * ideal)) if n else None
    peak = float(np.sqrt(np.max(fx * fx + fy * fy + fz * fz)) * EV_PER_ANGSTROM_TO_NN)
    clearance = float(gap.min())
    tracking = float(np.max(np.abs(phase)))
    # Mean dissipated power alone rewards oscillation. Also require forward output.
    power = delivered / config["ideal_work_ev"]
    checks = dict(
        completed=status == "completed",
        ratio=measured is not None and abs(measured - 1) <= 0.05,
        throughput=speed is not None and 0.8 <= speed <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=peak <= config["request"]["support_nn"],
        clearance=clearance >= 0.68,
        phase=tracking <= 0.30,
        energy=balance,
    )
    failures = [k for k, ok in checks.items() if not ok]
    return dict(
        steps=n,
        elapsed_ps=float(t[-1]),
        status=status,
        ratio_fraction=measured,
        throughput=speed,
        late_throughput=late,
        driver_turns=float((x[-1] - x[0]) / (2 * math.pi)),
        follower_turns=float((y[-1] - y[0]) / (2 * math.pi)),
        peak_speed_ratio=float(np.abs(u / target).max()),
        peak_phase_teeth=tracking,
        peak_reaction_nn=peak,
        min_r_over_sigma=clearance,
        net_work_ev=supplied,
        positive_work_ev=positive,
        load_work_ev=delivered,
        delta_driver_ev=float(kin_a),
        delta_follower_ev=float(kin_b),
        delta_contact_ev=float(e[-1] - e[0]),
        delta_energy_ev=change,
        energy_error_ev=residual,
        energy_error_fraction=error,
        delivery_fraction=fraction,
        work_vs_ideal=power,
        admissible=not failures,
        failures=failures,
        credit=min(1.0, power) if not failures else 0.0,
    )


def run(pair, mount, request: duty.Duty, *, pitches=None, cold=False, gain=1.0, record=False):
    """The target sets drag and the initial warm speed, never either shaft trajectory."""
    if (
        len(request.loads) != 1
        or type(cold) is not bool
        or not duty.number(gain)
        or not 0.1 <= gain <= 3
        or pitches is not None
        and (type(pitches) is not int or not 1 <= pitches <= 128)
    ):
        raise ValueError("Expected one load, 1 to 128 pitches and a torque gain of 0.1 to 3")
    mesh, span, axial, clock = duty.prepare(pair, mount, request)
    a, b = mesh.driver, mesh.follower
    if pitches is None:
        pitches = math.lcm(a.teeth, b.teeth)
    span_time = pitches * request.pitch_ps
    n = 2 * math.ceil(0.5 * span_time / request.dt_ps)
    if not 2 <= n <= 2_000_000:
        raise ValueError("Too many torque integration steps")
    dt = span_time / n
    load = request.loads[0] / EV_TO_PN_NM
    torque = request.loads[0] * mesh.ratio * gain
    target = math.copysign(a.period / request.pitch_ps, load)
    ideal = -target * mesh.ratio
    ia, ib = [r.inertia * dynamics.INERTIA_CONVERSION for r in (a, b)]
    if min(ia, ib) <= 0:
        raise ValueError("Both rotors must have nonzero inertia")
    decay = math.exp(-dt * abs(load / ideal) / ib)
    cfg = asdict(request)
    cfg["loads"] = list(request.loads)
    result = dict(
        version="constant-torque-v1",
        request=cfg,
        span_angstrom=span,
        axial_angstrom=axial,
        clock=clock,
        cold=cold,
        pitches=pitches,
        dt_ps=dt,
        requested_steps=n,
        torque_pn_nm=torque,
        gain=gain,
        target_driver_rad_ps=target,
        ratio=mesh.ratio,
        driver_inertia_ev_ps2=ia,
        follower_inertia_ev_ps2=ib,
        drag_ev_ps=abs(load / ideal),
        ideal_work_ev=span_time * abs(load * ideal),
    )
    try:
        phase = dynamics.initialize(mesh, span, axial, clock, 0 if cold else load, request.scale)
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        result.update(
            status="unseated",
            steps=0,
            reason=str(exc),
            admissible=False,
            credit=0.0,
            failures=["unseated"],
        )
        return result, None
    result["initial_phase_teeth"] = phase
    params = [
        span,
        axial,
        request.scale,
        a.period,
        b.period,
        math.pi + b.period * (clock + 0.5),
        phase,
        dt,
        ia,
        ib,
        decay,
        torque / EV_TO_PN_NM,
        0 if cold else target,
        0 if cold else ideal,
    ]
    trace = integrate(mesh, params, n)
    result.update(metrics(trace, result))
    return result, trace if record else None
