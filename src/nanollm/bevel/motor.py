"""An input with finite inertia and bounded torque on the right-angle assembly."""

from __future__ import annotations

import ctypes
import math
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from . import contact, service
from . import dynamics as d

SOURCE = Path(__file__).with_suffix(".c")


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as scratch:
        dest = Path(scratch) / "motor.so"
        subprocess.run(["cc", *contact.OPTIONS, str(SOURCE), "-lm", "-o", str(dest)], check=True)
        kernel = ctypes.CDLL(str(dest))
    n = ctypes.c_int
    matrix = contact.ARRAY
    kernel.bevel_motor.argtypes = [
        n,
        matrix,
        n,
        matrix,
        n,
        matrix,
        matrix,
        n,
        n,
        contact.SINGLE,
        matrix,
    ]
    kernel.bevel_motor.restype = n
    return kernel


@dataclass(frozen=True)
class Motor:
    """Bias and limit in multiples of nominal load. Gain multiplies fractional speed error."""

    bias: float = 1.0
    gain: float = 0.0
    limit: float = 1.0
    inertia: float = 1.0
    interval_ps: float = 0.5

    def __post_init__(self):
        for v, a, b in (
            (self.bias, 0, 20),
            (self.gain, 0, 100),
            (self.limit, 0, 20),
            (self.inertia, 1, 100),
            (self.interval_ps, 0.001, 20),
        ):
            if type(v) not in (float, int) or not math.isfinite(v) or not a <= v <= b:
                raise ValueError("Invalid motor command or inertia")

    def stride(self, trial):
        step = trial.end / trial.steps
        return min(trial.steps, max(1, round(self.interval_ps / step)))

    def command(self, trial, time, speed):
        target = np.minimum(1, time / trial.pitch_ps) if trial.cold else 1.0
        return (trial.load / d.TORQUE) * np.clip(
            self.bias + self.gain * (target - speed / trial.omega), 0, self.limit
        )


class Motion(NamedTuple):
    design: d.Design
    trial: d.Run
    settings: Motor
    trace: np.ndarray
    housing_bound: float


def solve(design, trial, support, settings):
    s = d.assembly()
    a, b = (contact.packed(x, 10) for x in s.meshing(design.mount))
    args = np.array(
        [
            trial.end / trial.steps,
            trial.omega,
            trial.pitch_ps if trial.cold else 0.0,
            s.drive.inertia * settings.inertia,
            s.output.inertia,
            abs(trial.load / (d.TORQUE * trial.omega)),
            trial.start * d.PITCH,
            (trial.start + design.phase) * d.PITCH,
            design.input_tube * math.tau,
            design.output_tube * math.tau,
            trial.load / d.TORQUE,
            settings.bias,
            settings.gain,
            settings.limit,
        ],
        np.float64,
    )
    tr = np.empty((trial.steps + 1, 26))
    n = library().bevel_motor(
        len(a),
        a,
        len(b),
        b,
        len(support.drive),
        support.drive,
        support.output,
        trial.steps,
        settings.stride(trial),
        args,
        tr,
    )
    if not 0 < n <= len(tr) or not np.isfinite(tr[:n]).all():
        raise ValueError("Failed bounded drive")
    return Motion(design, trial, settings, tr[:n].copy() if n < len(tr) else tr, support.bound())


def loads(sim):
    """The optional extra inertia is balanced. Keep both sides of motor command changes."""
    design, trial, m, t, _ = sim
    s = d.assembly()
    drag = abs(trial.load / (d.TORQUE * trial.omega))
    ia = s.drive.inertia * m.inertia
    command = t[:, 25]
    current = np.r_[command[:-1], command[max(0, len(t) - 2)]]
    previous = np.r_[command[0], command[:-1]]
    out = d.required_force(
        s.output, t[:, 2], t[:, 3], (t[:, 7] - drag * t[:, 3]) / s.output.inertia
    )
    mesh = t[:, 9:12]
    a = Rotation.from_rotvec(s.drive.axis * design.input_tube * math.tau).apply(t[:, 12:15])
    b = Rotation.from_rotvec(s.output.axis * design.output_tube * math.tau).apply(t[:, 15:18])

    def guide(torque):
        return d.required_force(s.drive, t[:, 1], t[:, 24], (t[:, 6] + torque) / ia) + mesh - a

    g, h = guide(previous), guide(current)
    req = np.where((np.linalg.norm(g, axis=1) > np.linalg.norm(h, axis=1))[:, None], g, h)
    return dict(mesh=mesh, shaft_a=a, shaft_b=b, guide_a=req, guide_b=out - mesh - b)


def command_trace(sim):
    """Rebuild the commanded torque from only the speed available on each sampling tick."""
    _, q, m, t, _ = sim
    stride = m.stride(q)
    idx = np.arange(len(t) - 1) // stride * stride
    return np.r_[m.command(q, t[idx, 0], t[idx, 24]), 0.0]


def summarize(sim):
    des, q, m, t, bound = sim
    time, a, b, v, work, pe = t[:, :6].T
    u, command = t[:, 24], t[:, 25]
    w = q.omega
    if not np.allclose(command_trace(sim), command, atol=5e-11, rtol=1e-12):
        raise ValueError("Command changed between measurements")
    body = d.assembly()
    ia = body.drive.inertia * m.inertia
    ib = body.output.inertia
    kinetic = 0.5 * (ia * u**2 + ib * v**2)
    change = (pe[-1] - pe[0]) + (kinetic[-1] - kinetic[0])
    increments = np.diff(a) * command[:-1]
    positive = np.maximum(0, increments).sum()
    net = increments.sum()
    supply = positive + max(0.0, -change)
    residual = net - work[-1] - change
    target = q.pitches * d.PITCH * np.sign(w)
    # The second half is at the full requested speed even after a one-pitch ramp.
    half = q.steps // 2

    def late(x):
        if len(x) != q.steps + 1:
            return None
        return float((x[-1] - x[half]) / (w * (time[-1] - time[half])))

    if t[-1, 8] < 0.62:
        state = "collision"
    elif abs(b[-1] - a[-1]) > 0.45 * d.PITCH:
        state = "slipped"
    elif len(t) != q.steps + 1:
        raise ValueError("Unknown stop")
    else:
        state = "completed"
    da, db = a[-1] - a[0], b[-1] - b[0]
    signals = command[:-1] / (q.load / d.TORQUE)
    peak = {k: float(d.NN * np.linalg.norm(x, axis=1).max()) for k, x in loads(sim).items()}
    return dict(
        design=asdict(des),
        trial=asdict(q),
        motor=asdict(m),
        status=state,
        steps=len(t) - 1,
        dt_ps=q.end / q.steps,
        stride=m.stride(q),
        elapsed_ps=float(time[-1]),
        ratio=float(db / da) if abs(da) > 1e-12 else 0.0,
        input_fraction=float(da / target),
        output_fraction=float(db / target),
        late_input=late(a),
        late_output=late(b),
        phase_teeth=float(abs(b - a).max() / d.PITCH),
        r_over_sigma=float(np.min(t[:, 8])),
        bearing_ratio_bound=bound,
        peak_nn=peak,
        peak_input_pn_nm=float(abs(command).max() * d.TORQUE),
        peak_input_speed=float(abs(u).max() / abs(w)),
        peak_output_speed=float(abs(v).max() / abs(w)),
        fraction_at_limit=float((signals >= m.limit - 1e-12).mean()) if len(signals) else 0.0,
        fraction_zero=float((signals <= 1e-12).mean()) if len(signals) else 0.0,
        load_ev=float(work[-1]),
        motor_positive_ev=float(positive),
        net_ev=float(net),
        change_ev=float(change),
        residual_ev=float(residual),
        initial_ke_ev=float(kinetic[0]),
        final_ke_ev=float(kinetic[-1]),
        initial_pe_ev=float(pe[0]),
        final_pe_ev=float(pe[-1]),
        relative_error=float(abs(residual) / max(positive, abs(change), work[-1], 1e-8)),
        delivery=float(work[-1] / supply if supply > 0 else 0.0),
    )


def grade(row, gates, *, tolerance=0.05):
    bad = service.failures(row, gates)
    for label in ("input_fraction", "output_fraction", "late_input", "late_output"):
        if row[label] is None or abs(row[label] - 1) > tolerance:
            bad.append(label)
    return dict(row, violations=bad, credit=0.0 if bad else row["delivery"])
