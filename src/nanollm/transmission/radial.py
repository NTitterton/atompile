"""Allow passive radial travel on the output shaft while imposing the driver angle."""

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

LIBRARY = Path(__file__).with_name("_radial.so")
STROKE = 1.5
# 1 eV/angstrom^2 is 16.02176634 N/m.
TO_NEWTON_PER_METER = 10 * EV_PER_ANGSTROM_TO_NN
COLUMNS = (
    "time_ps",
    "driver_rad",
    "follower_rad",
    "follower_rad_ps",
    "travel_angstrom",
    "velocity_angstrom_ps",
    "load_work_ev",
    "mount_heat_ev",
    "contact_energy_ev",
    "fx_ev_a",
    "fy_ev_a",
    "fz_ev_a",
    "driver_contact_torque_ev",
    "follower_contact_torque_ev",
    "min_r_over_sigma",
    "phase_teeth",
)


@lru_cache(maxsize=1)
def integrator():
    f = ctypes.CDLL(str(LIBRARY)).radial_pair
    mat = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    f.argtypes = [ctypes.c_int, mat, ctypes.c_int, mat, vec, ctypes.c_int, mat]
    f.restype = ctypes.c_int
    return f


def integrate(mesh, params, n, *, direct=False):
    p = np.ascontiguousarray(params, dtype=np.float64)
    if p.shape != (16,) or not np.isfinite(p).all() or not 1 <= n <= 2_000_000:
        raise ValueError("Bad radial integration settings")
    trace = np.empty((n + 1, len(COLUMNS)))
    if not direct:
        a, b = packing(mesh.driver.atoms), packing(mesh.follower.atoms)
        count = integrator()(len(a), a, len(b), b, p, n, trace)
        if not 1 <= count <= n + 1:
            raise ValueError(f"Radial integration failed, kernel status {count}")
        return trace[:count]
    (
        span,
        axial,
        scale,
        pa,
        pb,
        start,
        phase,
        ramp,
        rate,
        dt,
        inertia,
        drag,
        mass,
        k,
        damp,
        stroke,
    ) = p
    y = start + phase * pb
    v = 0.0 if ramp else -rate * pb / pa
    x = u = work = heat = tb = fx = 0.0
    for i in range(n + 1):
        t = i * dt
        alpha = rate * (
            0.5 * (t - ramp / math.pi * math.sin(math.pi * t / ramp))
            if t < ramp
            else t - 0.5 * ramp
        )
        if i:
            v += tb * dt / (2 * inertia)
            y += dt * (v + v * drag) / 2
            work += 0.5 * inertia * (v**2 - (drag * v) ** 2)
            v *= drag
            if k:
                u += (fx - k * x) * dt / (2 * mass)
                x += dt * (u + u * damp) / 2
                heat += 0.5 * mass * (u**2 - (damp * u) ** 2)
                u *= damp
        e, fx, fy, fz, ta, tb, _, gap = mesh.contacts([alpha, y, span + x, axial], scale=scale)
        if i:
            v += tb * dt / (2 * inertia)
            if k:
                u += (fx - k * x) * dt / (2 * mass)
        error = alpha / pa + (y - start) / pb
        trace[i] = (t, alpha, y, v, x, u, work, heat, e, fx, fy, fz, ta, tb, gap, error)
        if abs(error) > 0.45 or gap < 0.62 or abs(x) > stroke:
            return trace[: i + 1]
    return trace


def metrics(trace, cfg):
    if (
        trace.ndim != 2
        or trace.shape[1] != len(COLUMNS)
        or not len(trace)
        or not np.isfinite(trace).all()
    ):
        raise ValueError("Incomplete radial trajectory")
    t, a, b, v, x, u, load, heat, e, fx, fy, fz, ta, tb, gap, phase = trace.T
    stiffness = cfg["spring_ev_a2"]
    damping = cfg["damping_ev_ps_a2"]
    mass = cfg["mass_ev_ps2_a2"]
    inertia = cfg["inertia_ev_ps2"]
    dt = cfg["dt_ps"]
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
    if (
        steps > cfg["requested_steps"]
        or status == "completed"
        and steps != cfg["requested_steps"]
        or not np.allclose(t, dt * np.arange(len(t)), atol=1e-10, rtol=0)
        or any(r[0] != 0 for r in (x, u, load, heat))
        or np.any(np.diff(load) < 0)
        or np.any(np.diff(heat) < 0)
        or not stiffness
        and np.any(x * x + u * u + heat > 0)
    ):
        raise ValueError("Truncated trace or invalid energy register")
    increments = np.diff(a)
    motor = -ta
    sign = math.copysign(1, cfg["rate_rad_ps"])
    net = float((increments * (motor[1:] + motor[:-1])).sum() / 2)
    positive = np.maximum(0.0, sign * motor)
    cost = float((np.abs(increments) * (positive[1:] + positive[:-1])).sum() / 2)
    change = dict(
        contact_ev=float(e[-1] - e[0]),
        rotation_ev=float(0.5 * inertia * (v[-1] ** 2 - v[0] ** 2)),
        translation_ev=float(0.5 * mass * u[-1] ** 2),
        spring_ev=float(0.5 * stiffness * x[-1] ** 2),
    )
    delta = sum(change.values())
    useful = float(load[-1])
    loss = float(heat[-1])
    residual = net - useful - loss - delta
    error = abs(residual) / max(1e-8, cost, useful + loss, abs(delta))
    supplied = cost + max(0.0, -delta)
    fraction = useful / supplied if supplied > 1e-10 and status == "completed" else None
    ratio = float(-(b[-1] - b[0]) / (a[-1] * cfg["ratio"])) if a[-1] else 0.0
    accurate = fraction is not None and error <= 0.005 and 0 <= fraction <= 1 + 2 * error + 1e-8
    # The fixed input shaft still carries the full contact reaction. The follower
    # guide carries the transverse force, spring force and dashpot force.
    radial = stiffness * x + damping * u if stiffness else fx
    transverse = fy**2 + fz**2
    driver = float(np.sqrt(np.max(fx**2 + transverse)) * EV_PER_ANGSTROM_TO_NN)
    follower = float(np.sqrt(np.max(radial**2 + transverse)) * EV_PER_ANGSTROM_TO_NN)
    limit = cfg["request"]["support_nn"]
    failures = []
    if status != "completed":
        failures.append(status)
    elif not accurate:
        failures.append("accounting")
    for k, bad in (
        ("tracking", abs(1 - ratio) > 0.05),
        ("clearance", gap.min() < 0.68),
        ("phase", np.max(abs(phase)) > 0.30),
        ("driver", driver > limit),
        ("follower", follower > limit),
    ):
        if bad:
            failures.append(k)
    return dict(
        status=status,
        steps=steps,
        elapsed_ps=float(t[-1]),
        admissible=not failures,
        failures=failures,
        accurate=accurate,
        ratio_fraction=ratio,
        delivery_fraction=fraction,
        credit=0.0 if failures else min(1.0, fraction),
        min_r_over_sigma=float(gap.min()),
        peak_phase_teeth=float(np.max(abs(phase))),
        peak_driver_nn=driver,
        peak_follower_nn=follower,
        peak_reaction_nn=max(driver, follower),
        min_travel_angstrom=float(x.min()),
        max_travel_angstrom=float(x.max()),
        rms_travel_angstrom=float(np.sqrt(np.mean(x * x))),
        net_work_ev=net,
        positive_work_ev=cost,
        load_work_ev=useful,
        mount_heat_ev=loss,
        delta_energy_ev=delta,
        stored=change,
        energy_error_ev=residual,
        energy_error_fraction=error,
    )


def run(
    pair,
    mount,
    request,
    *,
    stiffness=100.0,
    zeta=0.3,
    cold=False,
    pitches=None,
    record=False,
    direct=False,
):
    """Release the follower radially at its previously fixed, preloaded position.

    Stiffness uses N/m. Pass None for a fixed shaft. The radial mass equals the
    follower atom mass. Ignore off-center inertial coupling and guide friction.
    """
    if (
        len(request.loads) != 1
        or type(cold) is not bool
        or stiffness is not None
        and (not duty.number(stiffness) or not 5 <= stiffness <= 2000)
        or not duty.number(zeta)
        or not 0 <= zeta <= 2
        or pitches is not None
        and (type(pitches) is not int or not 1 <= pitches <= 128)
    ):
        raise ValueError("Use one load, 5 to 2000 N/m, damping ratio 0 to 2 and 1 to 128 pitches")
    mesh, d, h, clock = duty.prepare(pair, mount, request)
    a, b = mesh.driver, mesh.follower
    if pitches is None:
        pitches = math.lcm(a.teeth, b.teeth)
    ramp = request.pitch_ps if cold else 0.0
    duration = pitches * request.pitch_ps + 0.5 * ramp
    n = math.ceil(duration / request.dt_ps)
    dt = duration / n
    load = request.loads[0] / EV_TO_PN_NM
    rate = math.copysign(a.period / request.pitch_ps, load)
    inertia = b.inertia * dynamics.INERTIA_CONVERSION
    weights = np.where(b.atoms.numbers == 1, 1.008, 12.011)
    mass = float(weights.sum()) * dynamics.INERTIA_CONVERSION
    offset = float(np.linalg.norm(np.average(b.atoms.xyz[:, :2], weights=weights, axis=0)))
    k = (stiffness or 0.0) / TO_NEWTON_PER_METER
    c = 2 * zeta * math.sqrt(mass * k)
    if n > 2_000_000 or min(inertia, mass) <= 0 or d <= 2 * STROKE:
        raise ValueError("Invalid rotor or excessive duration")
    drag = abs(load / (rate * mesh.ratio))
    spec = asdict(request)
    spec["loads"] = list(request.loads)
    config = dict(
        version="passive-support-v1",
        request=spec,
        span_angstrom=d,
        axial_angstrom=h,
        clock=clock,
        requested_steps=n,
        dt_ps=dt,
        cold=cold,
        pitches=pitches,
        ratio=mesh.ratio,
        stroke_angstrom=STROKE,
        stiffness_n_m=stiffness,
        damping_ratio=zeta if stiffness is not None else None,
        spring_ev_a2=k,
        damping_ev_ps_a2=c,
        mass_ev_ps2_a2=mass,
        inertia_ev_ps2=inertia,
        centroid_offset_angstrom=offset,
        rate_rad_ps=rate,
        drag_ev_ps=drag,
    )
    try:
        phase = dynamics.initialize(mesh, d, h, clock, 0 if cold else load, request.scale)
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        return dict(
            **config,
            status="unseated",
            reason=str(exc),
            steps=0,
            admissible=False,
            accurate=False,
            credit=0.0,
            failures=["unseated"],
        ), None
    params = (
        d,
        h,
        request.scale,
        a.period,
        b.period,
        math.pi + b.period * (0.5 + clock),
        phase,
        ramp,
        rate,
        dt,
        inertia,
        math.exp(-dt * drag / inertia),
        mass,
        k,
        math.exp(-dt * c / mass),
        STROKE,
    )
    trace = integrate(mesh, params, n, direct=direct)
    result = dict(**config, initial_phase_teeth=phase, **metrics(trace, config))
    return result, trace if record else None
