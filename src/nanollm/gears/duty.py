"""Continue the same moving gear pair through successive changes in the viscous load."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np

from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM

from . import beam, dynamics, kinetic
from .parts import Mesh, packing

UNSEATED = (
    "No initial collision-free mesh",
    "Initial load is outside the engagement",
    "Unresolved initial load",
)
COLUMNS = (*dynamics.COLUMNS, "load_work_ev")


def number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


@dataclass(frozen=True)
class Duty:
    """One signed torque at the target output speed for each full driver turn."""

    loads: tuple[float, ...]
    pitch_ps: float
    dt_ps: float = 0.005
    support_nn: float = 8.0
    start: int = 0
    span_delta: float = 0.0
    axial_delta: float = 0.0
    scale: float = 1.0

    def __post_init__(self):
        if (
            not isinstance(self.loads, tuple)
            or not 1 <= len(self.loads) <= 16
            or not all(number(x) and 0 < abs(x) <= 2000 for x in self.loads)
            or any(x * self.loads[0] <= 0 for x in self.loads)
            or type(self.start) is not int
            or self.start < 0
            or not all(number(x) for k, x in asdict(self).items() if k != "loads")
            or not 15 <= self.pitch_ps <= 60
            or not 0.001 <= self.dt_ps <= 0.02
            or not 3 <= self.support_nn <= 16
            or abs(self.span_delta) > 0.5
            or abs(self.axial_delta) > 1
            or not 0.95 <= self.scale <= 1.05
        ):
            raise ValueError("Use finite, nonzero same-direction loads within the operating range")


def prepare(mesh, mount, duty):
    """Re-index the initial driver tooth, with the opposite change on its mate."""
    if (
        mount.tracks != 1
        or type(mount.clock) is not int
        or not 0 <= mount.clock < mesh.follower.teeth
        or duty.start >= mesh.driver.teeth
    ):
        raise ValueError("Expected a single track and valid tooth indices")
    a = mesh.driver
    if duty.start:
        mesh = Mesh(beam.reorient(a, duty.start * a.period), mesh.follower)
    span = mount.span + duty.span_delta
    axial = mount.axial + duty.axial_delta
    clock = (mount.clock - duty.start) % mesh.follower.teeth
    if not (0 < span < 300 and abs(axial) <= 25):
        raise ValueError("Invalid mounting error")
    return mesh, span, axial, clock


def boundary(last, first):
    """The load can change, but no impulse, reseating or energy jump is allowed."""
    jump = np.abs(first - last)
    limits = np.array([1e-8, 1e-11, 1e-11, 1e-12, 1e-11, 1e-8, 1e-7, 1e-7, 1e-9, 1e-7, 1e-11])
    if jump.shape != (len(COLUMNS),) or not np.all(jump <= limits):
        raise ValueError(f"Restart changed mechanical state at a load boundary {jump}")
    return float(np.max(jump / limits))


def measure(trace, ratio, inertia, requested_steps, support):
    """Integrate signed motor work and the positive part independently of the drag quadrature."""
    t, a, b, v, phase, potential, motor, _, clear, reactions, useful = trace.T
    status = (
        "slipped" if abs(phase[-1]) > 0.45 else "collision" if clear[-1] < 0.62 else "completed"
    )
    n = len(t) - 1
    if status == "completed" and n != requested_steps:
        raise ValueError("Truncated duty cycle")
    increments = np.diff(a)
    sign = 1.0 if a[-1] >= a[0] else -1.0
    net = float((increments * ((motor[1:] + motor[:-1]) * 0.5)).sum())
    drive = np.maximum(0.0, sign * motor)
    positive = float(np.sum(sign * increments * (drive[1:] + drive[:-1]) * 0.5))
    delivered = float(useful[-1] - useful[0])
    delta = float(potential[-1] - potential[0] + 0.5 * inertia * (v[-1] ** 2 - v[0] ** 2))
    error = net - delivered - delta
    residual = abs(error) / max(1e-8, positive, delivered, abs(delta))
    supply = positive + max(0.0, -delta)
    travel = float(a[-1] - a[0]) * ratio
    speed = float((b[0] - b[-1]) / travel) if travel else None
    efficiency = (
        delivered / supply if supply > 1e-10 and status == "completed" and residual < 0.02 else None
    )
    data = dict(
        status=status,
        steps=n,
        elapsed_ps=float(t[-1] - t[0]),
        ratio_fraction=speed,
        peak_phase_teeth=float(np.abs(phase).max()),
        phase_std_teeth=float(np.std(phase)),
        peak_reaction_nn=float(reactions.max()),
        peak_motor_torque_pn_nm=float(np.abs(motor).max()) * EV_TO_PN_NM,
        min_r_over_sigma=float(clear.min()),
        positive_work_ev=positive,
        net_work_ev=net,
        load_work_ev=delivered,
        delta_energy_ev=delta,
        energy_error_ev=error,
        energy_error_fraction=residual,
        delivery_fraction=efficiency,
    )
    scalars = {
        k: np.asarray(x if x is not None else np.nan) for k, x in data.items() if k != "status"
    }
    scalars.update(
        state=np.asarray(kinetic.STATES.index(status)), completion=np.asarray(n / requested_steps)
    )
    score, ok, accurate = kinetic.assess(scalars, support, "delivery")
    data.update(accurate=bool(accurate), admissible=bool(ok), utility=float(score))
    return data


def run(pair, mount, duty: Duty, *, record=False):
    """Turn the driver at fixed speed. Each switch occurs after a complete input turn.

    The native integrator uses a local zero for the driver angle. After one
    revolution the same reference geometry is exact up to roundoff. Continue
    the absolute follower angle, velocity and cumulative dissipated work.
    """
    mesh, span, axial, clock = prepare(pair, mount, duty)
    a, b = mesh.driver, mesh.follower
    duration = a.teeth * duty.pitch_ps
    n = math.ceil(duration / duty.dt_ps)
    count = len(duty.loads)
    if not 1 <= count * n <= 5_000_000:
        raise ValueError("Too many steps for one run")
    dt = duration / n
    rate = math.copysign(a.period / duty.pitch_ps, duty.loads[0])
    desired = -rate * mesh.ratio
    inertia = b.inertia * dynamics.INERTIA_CONVERSION
    start = math.pi + b.period * (clock + 0.5)
    config = asdict(duty)
    config["loads"] = list(duty.loads)
    result = dict(
        version="load-steps-v1",
        schedule=config,
        span_angstrom=span,
        axial_angstrom=axial,
        clock=clock,
        driver_teeth=a.teeth,
        follower_teeth=b.teeth,
        dt_ps=dt,
        steps_per_turn=n,
        blocks=[],
        maximum_restart_tolerance_fraction=0.0,
        follower_inertia_ev_ps2=inertia,
    )
    try:
        phase = dynamics.initialize(
            mesh, span, axial, clock, duty.loads[0] / EV_TO_PN_NM, duty.scale
        )
    except ValueError as exc:
        if str(exc) not in UNSEATED:
            raise
        result.update(status="unseated", reason=str(exc), admissible=False, credit=0.0, steps=0)
        return result, None
    integrate = dynamics.integrator()
    x, y = packing(a.atoms), packing(b.atoms)
    trace = np.empty((count * n + 1, len(COLUMNS)), dtype=np.float64)
    velocity = desired
    useful = 0.0
    for i, load in enumerate(duty.loads):
        bias = start + i * duration * desired
        drag = abs(load / EV_TO_PN_NM / desired)
        decay = math.exp(-dt * drag / inertia)
        params = np.array(
            [
                [
                    span,
                    axial,
                    duty.scale,
                    bias,
                    phase,
                    a.period,
                    b.period,
                    0.0,
                    rate,
                    dt,
                    inertia,
                    decay,
                    EV_PER_ANGSTROM_TO_NN,
                    velocity,
                ]
            ],
            dtype=np.float64,
        )
        p = n * i
        block = trace[p : p + n + 1]
        if i:
            last = block[0].copy()
        length = integrate(len(x), x, len(y), y, params, n, block)
        if not 0 < length <= n + 1:
            raise ValueError("Integration failed")
        block = block[:length]
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite integration output")
        block[:, 0] += i * duration
        block[:, 1] += i * duration * rate
        block[:, 10] += useful
        if i:
            jump = boundary(last, block[0])
            result["maximum_restart_tolerance_fraction"] = max(
                result["maximum_restart_tolerance_fraction"], jump
            )
            block[0] = last
        m = measure(block, mesh.ratio, inertia, n, duty.support_nn)
        m.update(
            load_pn_nm=load,
            drag_ev_ps=drag,
            first_step=p,
            last_step=p + length - 1,
            start=dict(zip(COLUMNS, block[0].tolist(), strict=True)),
            end=dict(zip(COLUMNS, block[-1].tolist(), strict=True)),
            peak_step=p + int(np.argmax(block[:, 9])),
        )
        result["blocks"].append(m)
        if m["status"] != "completed":
            break
        velocity = float(block[-1, 3])
        phase = float(block[-1, 4])
        useful = float(block[-1, 10])
    trace = trace[: p + length]
    total = measure(trace, mesh.ratio, inertia, n * count, duty.support_nn)
    for key in ("positive_work_ev", "net_work_ev", "load_work_ev", "delta_energy_ev"):
        if not math.isclose(
            total[key], sum(b[key] for b in result["blocks"]), abs_tol=1e-8, rel_tol=1e-10
        ):
            raise ValueError("Inconsistent work across load intervals")
    passed = total["admissible"] and all(b["admissible"] for b in result["blocks"])
    result.update(
        status=total["status"],
        steps=total["steps"],
        overall=total,
        admissible=passed,
        credit=min(1.0, total["delivery_fraction"]) if passed else 0.0,
    )
    return result, trace if record else None
