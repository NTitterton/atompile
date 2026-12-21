"""Constant torque, two massive rotors and a sliding output shaft."""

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

from . import radial, torque

COLUMNS = (*torque.COLUMNS, "travel_angstrom", "velocity_angstrom_ps", "mount_heat_ev")
LIBRARY = Path(__file__).with_name("_coupled.so")


@lru_cache(maxsize=1)
def integrator():
    f = ctypes.CDLL(str(LIBRARY)).coupled_pair
    mat = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, mat, ctypes.c_int, mat, vec, ctypes.c_int, mat]
    f.restype = ctypes.c_int
    return f


def integrate(mesh, params, n, *, direct=False):
    """Split the two linear drag terms and integrate each by exact exponential decay."""
    p = np.ascontiguousarray(params, dtype=np.float64)
    if p.shape != (18,) or not np.isfinite(p).all() or not 1 <= n <= 2_000_000:
        raise ValueError("Bad joint integration settings")
    trace = np.empty((n + 1, len(COLUMNS)))
    if not direct:
        a, b = packing(mesh.driver.atoms), packing(mesh.follower.atoms)
        count = integrator()(len(a), a, len(b), b, p, n, trace)
        if not 1 <= count <= n + 1:
            raise ValueError(f"Joint integration failed, kernel status {count}")
        return trace[:count]
    # Direct validation path. Recompute all contacts from the original CAD coordinates.
    (
        span,
        axial,
        scale,
        pa,
        pb,
        start,
        phase,
        dt,
        ia,
        ib,
        decay,
        motor,
        wa,
        wb,
        mass,
        k,
        damp,
        stroke,
    ) = p
    positions = np.array([0.0, start + pb * phase, 0.0])
    velocities = np.array([wa, wb, 0.0])
    masses = np.array([ia, ib, mass])
    damping = np.array([1.0, decay, damp])
    dissipation = np.zeros(3)
    acceleration = np.zeros(3)
    for i in range(n + 1):
        if i:
            half = velocities + 0.5 * dt * acceleration
            velocities = half * damping
            positions += 0.5 * dt * (half + velocities)
            dissipation += 0.5 * masses * (half**2 - velocities**2)
        a, b, x = positions
        e, fx, fy, fz, ta, tb, _, gap = mesh.contacts([a, b, span + x, axial], scale=scale)
        acceleration = np.array([motor + ta, tb, fx - k * x if k else 0.0]) / masses
        if i:
            velocities += 0.5 * dt * acceleration
        error = a / pa + (b - start) / pb
        trace[i] = (
            i * dt,
            a,
            b,
            *velocities[:2],
            dissipation[1],
            e,
            fx,
            fy,
            fz,
            ta,
            tb,
            gap,
            error,
            x,
            velocities[2],
            dissipation[2],
        )
        if abs(error) > 0.45 or gap < 0.62 or abs(x) > stroke:
            return trace[: i + 1]
    return trace


def metrics(trace, cfg):
    """Use actual shaft motion for the ratio, target motion for the throughput gates."""
    if (
        trace.ndim != 2
        or trace.shape[1] != len(COLUMNS)
        or not len(trace)
        or not np.isfinite(trace).all()
    ):
        raise ValueError("Malformed coupled trajectory")
    t, a, b, wa, wb, load, e, fx, fy, fz, _, _, gap, phase, x, v, heat = trace.T
    steps = len(t) - 1
    status = (
        "slipped"
        if abs(phase[-1]) > 0.45
        else "collision"
        if gap[-1] < 0.62
        else "travel"
        if abs(x[-1]) > cfg["stroke_angstrom"]
        else "completed"
    )
    k, c = cfg["spring_ev_a2"], cfg["damping_ev_ps_a2"]
    if (
        steps > cfg["requested_steps"]
        or (status == "completed" and steps != cfg["requested_steps"])
        or not np.allclose(t, cfg["dt_ps"] * np.arange(len(t)), atol=1e-10, rtol=0)
        or any(r[0] != 0 for r in (x, v, load, heat))
        or any(np.any(np.diff(r) < 0) for r in (load, heat))
        or (not k and np.any((x != 0) | (v != 0) | (heat != 0)))
        or np.any(
            (abs(phase[:-1]) > 0.45) | (gap[:-1] < 0.62) | (abs(x[:-1]) > cfg["stroke_angstrom"])
        )
    ):
        raise ValueError("Inconsistent motion or work record")
    motor = cfg["torque_pn_nm"] / EV_TO_PN_NM
    target, ratio = cfg["target_driver_rad_ps"], cfg["ratio"]
    ideal = -target * ratio
    # Keep each kinetic term so the energy account can be checked after serialization.
    change = dict(
        delta_driver_ev=float(cfg["driver_inertia_ev_ps2"] * (wa[-1] ** 2 - wa[0] ** 2) / 2),
        delta_follower_ev=float(cfg["follower_inertia_ev_ps2"] * (wb[-1] ** 2 - wb[0] ** 2) / 2),
        delta_contact_ev=float(e[-1] - e[0]),
        delta_translation_ev=float(cfg["mass_ev_ps2_a2"] * v[-1] ** 2 / 2),
        delta_spring_ev=float(k * x[-1] ** 2 / 2),
    )
    delta = sum(change.values())
    supplied = float(motor * (a[-1] - a[0]))
    cost = float(np.maximum(0.0, motor * np.diff(a)).sum())
    useful, loss = float(load[-1]), float(heat[-1])
    residual = supplied - useful - loss - delta
    error = abs(residual) / max(1e-8, cost, useful + loss, abs(delta))
    spent = cost + max(0.0, -delta)
    delivery = useful / spent if spent > 1e-10 and status == "completed" else None
    balance = error <= 0.005 and delivery is not None and 0 <= delivery <= 1 + 2 * error + 1e-8
    work = useful / cfg["ideal_work_ev"]
    advance = float((a[-1] - a[0]) * ratio)
    measured = float((b[0] - b[-1]) / advance) if abs(advance) > 1e-9 else None
    speed = float((b[-1] - b[0]) / (t[-1] * ideal)) if steps else None
    mid = steps // 2
    late = float((b[-1] - b[mid]) / ((t[-1] - t[mid]) * ideal)) if steps else None
    side = k * x + c * v if k else fx
    transverse = fy**2 + fz**2
    driver = float(np.sqrt(np.max(fx**2 + transverse)) * EV_PER_ANGSTROM_TO_NN)
    follower = float(np.sqrt(np.max(side**2 + transverse)) * EV_PER_ANGSTROM_TO_NN)
    peak = max(driver, follower)
    clearance, tracking = float(gap.min()), float(abs(phase).max())
    checks = dict(
        completed=status == "completed",
        ratio=measured is not None and abs(measured - 1) <= 0.05,
        throughput=speed is not None and 0.8 <= speed <= 1.2,
        settled=late is not None and 0.9 <= late <= 1.1,
        support=peak <= cfg["request"]["support_nn"],
        clearance=clearance >= 0.68,
        phase=tracking <= 0.30,
        energy=balance,
    )
    failed = [key for key, ok in checks.items() if not ok]
    return dict(
        status=status,
        steps=steps,
        elapsed_ps=float(t[-1]),
        admissible=not failed,
        failures=failed,
        credit=0.0 if failed else min(work, 1.0),
        delivery_fraction=delivery,
        work_vs_ideal=work,
        ratio_fraction=measured,
        throughput=speed,
        late_throughput=late,
        driver_turns=float((a[-1] - a[0]) / (2 * math.pi)),
        follower_turns=float((b[-1] - b[0]) / (2 * math.pi)),
        peak_speed_ratio=float(abs(wa / target).max()),
        peak_phase_teeth=tracking,
        min_r_over_sigma=clearance,
        peak_reaction_nn=peak,
        peak_driver_nn=driver,
        peak_follower_nn=follower,
        min_travel_angstrom=float(x.min()),
        max_travel_angstrom=float(x.max()),
        rms_travel_angstrom=float(np.sqrt(np.mean(x * x))),
        final_travel_angstrom=float(x[-1]),
        final_velocity_angstrom_ps=float(v[-1]),
        final_driver_rad_ps=float(wa[-1]),
        final_follower_rad_ps=float(wb[-1]),
        halfway_follower_turns=float((b[mid] - b[0]) / (2 * math.pi)),
        positive_work_ev=cost,
        net_work_ev=supplied,
        load_work_ev=useful,
        mount_heat_ev=loss,
        **change,
        delta_energy_ev=delta,
        energy_error_ev=residual,
        energy_error_fraction=error,
    )


def run(
    pair,
    mount,
    request: duty.Duty,
    *,
    stiffness=100.0,
    zeta=0.3,
    cold=False,
    pitches=None,
    gain=1.0,
    record=False,
    direct=False,
):
    """Hold input torque fixed. Set stiffness to None for the clamped-axis control."""
    if (
        len(request.loads) != 1
        or type(cold) is not bool
        or stiffness is not None
        and (not duty.number(stiffness) or not 5 <= stiffness <= 2000)
        or not duty.number(zeta)
        or not 0 <= zeta <= 2
        or not duty.number(gain)
        or not 0.1 <= gain <= 3
        or pitches is not None
        and (type(pitches) is not int or not 1 <= pitches <= 128)
    ):
        raise ValueError("Expected one load, valid support, 1 to 128 pitches and gain 0.1 to 3")
    mesh, d, h, clock = duty.prepare(pair, mount, request)
    a, b = mesh.driver, mesh.follower
    if pitches is None:
        pitches = math.lcm(a.teeth, b.teeth)
    duration = pitches * request.pitch_ps
    steps = 2 * math.ceil(0.5 * duration / request.dt_ps)
    dt = duration / steps
    load = request.loads[0] / EV_TO_PN_NM
    rate = math.copysign(a.period / request.pitch_ps, load)
    ideal = -rate * mesh.ratio
    motor = request.loads[0] * mesh.ratio * gain
    ia, ib = [r.inertia * dynamics.INERTIA_CONVERSION for r in (a, b)]
    weights = np.where(b.atoms.numbers == 1, 1.008, 12.011)
    mass = float(weights.sum()) * dynamics.INERTIA_CONVERSION
    offset = float(np.linalg.norm(np.average(b.atoms.xyz[:, :2], weights=weights, axis=0)))
    k = (stiffness or 0.0) / radial.TO_NEWTON_PER_METER
    c = 2 * zeta * math.sqrt(mass * k)
    if not 2 <= steps <= 2_000_000 or min(mass, ia, ib) <= 0 or d <= 2 * radial.STROKE:
        raise ValueError("Invalid rotor or excessive duration")
    drag = abs(load / ideal)
    spec = asdict(request)
    spec["loads"] = list(request.loads)
    cfg = dict(
        version="torque-and-support-v1",
        request=spec,
        span_angstrom=d,
        axial_angstrom=h,
        clock=clock,
        requested_steps=steps,
        dt_ps=dt,
        cold=cold,
        pitches=pitches,
        ratio=mesh.ratio,
        torque_pn_nm=motor,
        gain=gain,
        target_driver_rad_ps=rate,
        ideal_work_ev=duration * abs(load * ideal),
        driver_inertia_ev_ps2=ia,
        follower_inertia_ev_ps2=ib,
        drag_ev_ps=drag,
        stiffness_n_m=stiffness,
        damping_ratio=zeta if stiffness is not None else None,
        stroke_angstrom=radial.STROKE,
        spring_ev_a2=k,
        damping_ev_ps_a2=c,
        mass_ev_ps2_a2=mass,
        centroid_offset_angstrom=offset,
    )
    try:
        phase = dynamics.initialize(mesh, d, h, clock, 0 if cold else load, request.scale)
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(
            **cfg,
            status="unseated",
            reason=str(exc),
            steps=0,
            admissible=False,
            failures=["unseated"],
            credit=0.0,
        ), None
    params = (
        d,
        h,
        request.scale,
        a.period,
        b.period,
        math.pi + b.period * (clock + 0.5),
        phase,
        dt,
        ia,
        ib,
        math.exp(-dt * drag / ib),
        motor / EV_TO_PN_NM,
        0 if cold else rate,
        0 if cold else ideal,
        mass,
        k,
        math.exp(-dt * c / mass),
        radial.STROKE,
    )
    trace = integrate(mesh, params, steps, direct=direct)
    return dict(**cfg, initial_phase_teeth=phase, **metrics(trace, cfg)), trace if record else None
