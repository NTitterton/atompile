"""Sample both speeds before commanding torque on a compliant two-rotor drive."""

from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from nanollm.gears import duty, dynamics
from nanollm.gears.parts import packing
from nanollm.mechanics import EV_TO_PN_NM

from . import coupled, radial

LIBRARY = Path(__file__).with_name("_governor.so")
COLUMNS = (*coupled.COLUMNS, "next_gain")
CAP = 1.5
LIMIT = 6_000_000


@dataclass(frozen=True)
class Governor:
    interval_ps: float
    speed: float
    relative: float

    def __post_init__(self):
        if not all(map(duty.number, (self.interval_ps, self.speed, self.relative))) or (
            self.interval_ps <= 0 or min(self.speed, self.relative) < 0
        ):
            raise ValueError("Use a positive sample interval and nonnegative feedback gains")

    def read(self, u, v, bias):
        """Fraction of ideal speeds on the input and output, with sign."""
        raw = bias + self.speed * (1.0 - u) + self.relative * (v - u)
        return np.clip(raw, 0.0, CAP)

    def stride(self, dt, steps):
        raw = self.interval_ps / dt
        if not math.isfinite(raw) or not math.isclose(raw, round(raw), rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("Sampling must fall on a time step")
        n = round(raw)
        if n < 1 or steps % n:
            raise ValueError("Use a whole number of control intervals")
        return n


@lru_cache(maxsize=1)
def integrator():
    f = ctypes.CDLL(str(LIBRARY)).governed_pair
    mat = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vec = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    count = ctypes.c_int
    f.argtypes = [count, mat, count, mat, vec, count, count, count, vec, mat]
    f.restype = count
    return f


def playback(profile):
    if profile is None:
        return np.empty(0, np.float64)
    data = np.ascontiguousarray(profile, dtype=np.float64)
    if (
        data.ndim != 1
        or not len(data)
        or not np.isfinite(data).all()
        or data.min() < 0
        or data.max() > CAP
    ):
        raise ValueError("Replay requires a finite sequence of gains between zero and 1.5")
    return data


def signature(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def integrate(mesh, params, n, stride, profile=None):
    """The last column is zero at termination. All other rows command one or more future steps."""
    p = np.ascontiguousarray(params, dtype=np.float64)
    q = playback(profile)
    if (
        type(n) is not int
        or not 1 <= n <= LIMIT
        or type(stride) is not int
        or not 1 <= stride <= n
        or n % stride
        or len(q)
        and (n // stride) % len(q)
        or p.shape != (23,)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid controlled integration settings")
    a, b = packing(mesh.driver.atoms), packing(mesh.follower.atoms)
    trace = np.empty((n + 1, len(COLUMNS)))
    m = integrator()(len(a), a, len(b), b, p, n, stride, len(q), q, trace)
    if not 1 <= m <= n + 1:
        raise ValueError(f"Controlled integration failed, kernel status {m}")
    return trace[:m]


def verify_actions(trace, cfg, profile):
    """Independently recover the sampled actions from pre-step velocities."""
    ctrl = Governor(**cfg["controller"])
    steps = len(trace) - 1
    stride = ctrl.stride(cfg["dt_ps"], cfg["requested_steps"])
    gains = trace[:-1, -1]
    action = gains[::stride]
    if (
        trace[-1, -1] != 0
        or not np.isfinite(gains).all()
        or np.any(gains < 0)
        or np.any(gains > CAP)
        or not np.array_equal(np.repeat(action, stride)[:steps], gains)
    ):
        raise ValueError("Changed command between sample times")
    q = playback(profile)
    if len(q):
        if signature(q) != cfg["profile_sha256"] or cfg["requested_steps"] % (stride * len(q)):
            raise ValueError("Different playback")
        target = np.resize(q, len(action))
    else:
        if cfg["profile_sha256"] is not None:
            raise ValueError("Missing playback")
        rate = cfg["target_driver_rad_ps"]
        samples = trace[:-1:stride]
        target = ctrl.read(
            samples[:, 3] / rate, samples[:, 4] / (-rate * cfg["ratio"]), cfg["gain"]
        )
    if not np.allclose(action, target, atol=5e-13, rtol=0):
        raise ValueError("Command does not match pre-step observation")
    return action


def metrics(trace, cfg, profile=None):
    if trace.ndim != 2 or trace.shape[1] != len(COLUMNS) or not len(trace):
        raise ValueError("Invalid controlled trajectory")
    action = verify_actions(trace, cfg, profile)
    # Reuse mechanical limits, load dissipation and state functions. The old
    # energy check assumes constant torque, so rebuild all work and related gates.
    ordinary = dict(cfg, torque_pn_nm=cfg["bias_torque_pn_nm"])
    result = coupled.metrics(trace[:, :-1], ordinary)
    gains = trace[:-1, -1]
    multiplier = cfg["bias_torque_pn_nm"] / EV_TO_PN_NM
    work = multiplier * (gains / cfg["gain"]) * np.diff(trace[:, 1])
    cost, net = float(np.maximum(0.0, work).sum()), float(work.sum())
    delta = result["delta_energy_ev"]
    useful, heat = result["load_work_ev"], result["mount_heat_ev"]
    residual = net - useful - heat - delta
    err = abs(residual) / max(1e-8, cost, useful + heat, abs(delta))
    spent = cost + max(0.0, -delta)
    delivery = useful / spent if spent > 1e-10 and result["status"] == "completed" else None
    bad = [k for k in result["failures"] if k != "energy"]
    if delivery is None or not 0 <= delivery <= 1 + 2 * err + 1e-8 or err > 0.005:
        bad.append("energy")
    result.update(
        positive_work_ev=cost,
        net_work_ev=net,
        energy_error_ev=residual,
        energy_error_fraction=err,
        delivery_fraction=delivery,
        admissible=not bad,
        failures=bad,
        credit=0.0 if bad else min(result["work_vs_ideal"], 1.0),
        readings=len(action),
        action_sha256=signature(action),
        minimum_gain=float(action.min()) if len(action) else None,
        maximum_gain=float(action.max()) if len(action) else None,
        mean_gain=float(gains.mean()) if len(gains) else None,
        peak_motor_pn_nm=float(action.max() * abs(cfg["bias_torque_pn_nm"]) / cfg["gain"])
        if len(action)
        else 0.0,
        zero_steps=int(np.sum(gains == 0)),
        capped_steps=int(np.sum(gains == CAP)),
    )
    return result


def run(
    pair,
    mount,
    request,
    controller,
    *,
    stiffness,
    zeta,
    pitches,
    gain,
    cold=False,
    profile=None,
    record=False,
):
    """Sample the free shafts, or repeat a stored sequence without reading either shaft."""
    if (
        not isinstance(controller, Governor)
        or len(request.loads) != 1
        or type(cold) is not bool
        or not duty.number(stiffness)
        or not 5 <= stiffness <= 2000
        or not duty.number(zeta)
        or not 0 <= zeta <= 2
        or not duty.number(gain)
        or not 0.1 <= gain <= CAP
        or type(pitches) is not int
        or not 1 <= pitches <= 128
    ):
        raise ValueError("Invalid support, motor gain, controller or duration")
    tape = playback(profile)
    mesh, d, h, clock = duty.prepare(pair, mount, request)
    a, b = mesh.driver, mesh.follower
    duration = pitches * request.pitch_ps
    steps = 2 * math.ceil(0.5 * duration / request.dt_ps)
    dt = duration / steps
    stride = controller.stride(dt, steps)
    if len(tape) and steps % (stride * len(tape)):
        raise ValueError("Profile duration does not divide requested run")
    load = request.loads[0] / EV_TO_PN_NM
    rate = math.copysign(a.period / request.pitch_ps, load)
    ideal = -rate * mesh.ratio
    motor = request.loads[0] * mesh.ratio * gain
    ia, ib = [r.inertia * dynamics.INERTIA_CONVERSION for r in (a, b)]
    weights = np.where(b.atoms.numbers == 1, 1.008, 12.011)
    mass = float(weights.sum()) * dynamics.INERTIA_CONVERSION
    offset = float(np.linalg.norm(np.average(b.atoms.xyz[:, :2], weights=weights, axis=0)))
    k = stiffness / radial.TO_NEWTON_PER_METER
    c = 2 * zeta * math.sqrt(mass * k)
    if not 2 <= steps <= LIMIT or min(mass, ia, ib) <= 0 or d <= 2 * radial.STROKE:
        raise ValueError("Invalid rotor or excessive duration")
    drag = abs(load / ideal)
    spec = asdict(request)
    spec["loads"] = list(request.loads)
    cfg = dict(
        version="governed-support-v1",
        request=spec,
        controller=asdict(controller),
        profile_sha256=signature(tape) if len(tape) else None,
        span_angstrom=d,
        axial_angstrom=h,
        clock=clock,
        requested_steps=steps,
        dt_ps=dt,
        cold=cold,
        pitches=pitches,
        ratio=mesh.ratio,
        bias_torque_pn_nm=motor,
        gain=gain,
        target_driver_rad_ps=rate,
        ideal_work_ev=duration * abs(load * ideal),
        driver_inertia_ev_ps2=ia,
        follower_inertia_ev_ps2=ib,
        drag_ev_ps=drag,
        stiffness_n_m=stiffness,
        damping_ratio=zeta,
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
        rate,
        ideal,
        gain,
        controller.speed,
        controller.relative,
    )
    trace = integrate(mesh, params, steps, stride, profile)
    return dict(
        **cfg, initial_phase_teeth=phase, **metrics(trace, cfg, profile)
    ), trace if record else None
