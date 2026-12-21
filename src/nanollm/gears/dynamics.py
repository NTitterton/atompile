"""A driven rigid input and a free output under viscous load, on prescribed parallel axes."""

from __future__ import annotations

import ctypes
import math
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..lammps import initialization, tables, write_data
from ..mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from .parts import Mesh, kernel, packing

# (one unified atomic mass)*(A/ps)^2 in eV
INERTIA_CONVERSION = 1.66053906892e-27 * 1.0e4 / 1.602176634e-19
COLUMNS = (
    "time_ps",
    "drive_rad",
    "output_rad",
    "omega_rad_ps",
    "phase_teeth",
    "energy_ev",
    "drive_torque_ev",
    "contact_torque_ev",
    "min_r_over_sigma",
    "reaction_nn",
)


def initialize(mesh, span, axial, clock, load, scale, *, field=None):
    """Find the local engagement at the start using an independent dense scan."""
    deviation = np.linspace(-0.35, 0.35, 701)
    if field is None:
        field = mesh.contacts(mesh.poses(0, clock + deviation, span, axial), scale=scale)
    if field.shape != (len(deviation), 8) or not np.isfinite(field).all():
        raise ValueError("Expected one finite initial contact scan")
    cost = field[:, 0] - load * mesh.follower.period * deviation
    admissible = (field[:, 7] > 0.6) & (field[:, 0] < 20)
    mid = len(cost) // 2
    admissible[mid:] = np.logical_and.accumulate(admissible[mid:])
    admissible[mid::-1] = np.logical_and.accumulate(admissible[mid::-1])
    if not admissible.any():
        raise ValueError("No initial collision-free mesh")
    idx = int(np.argmin(np.where(admissible, cost, np.inf)))
    if idx in (0, len(deviation) - 1):
        raise ValueError("Initial load is outside the engagement")
    lo, hi = deviation[idx - 1], deviation[idx + 1]
    if field[idx - 1, 5] + load < 0 or field[idx + 1, 5] + load > 0:
        raise ValueError("Unresolved initial load")
    for _ in range(14):
        t = (lo + hi) * 0.5
        value = mesh.contacts(mesh.poses(0, clock + t, span, axial), scale=scale)[5] + load
        if value > 0:
            lo = t
        else:
            hi = t
    return float((lo + hi) / 2)


@dataclass(frozen=True)
class Motion:
    trace: np.ndarray
    metrics: dict


@lru_cache(maxsize=1)
def integrator():
    fn = ctypes.CDLL(str(Path(__file__).with_name("_trajectory.so"))).advance
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ptr, ctypes.c_int, ptr, ptr, ctypes.c_int, ptr]
    fn.restype = ctypes.c_int
    return fn


def drive(
    mesh: Mesh,
    span,
    axial,
    clock,
    load_pn_nm,
    *,
    pitch_ps=20.0,
    dt=0.01,
    pitches=None,
    scale=1.0,
    cold=False,
    phase=None,
    fast=False,
):
    """BAOAB splitting without noise. The O step delivers work to a viscous load.

    A warm start begins at the nominal gear speed in loaded equilibrium. A
    cold start ramps the driver over one pitch time from zero angular speed.
    The follower position and speed are integrated solely from the forces.
    """
    if pitches is None:
        pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
    if (
        not 0 < abs(load_pn_nm) <= 100000
        or not 0 < span < 300
        or abs(axial) > 25
        or not 0 <= clock < mesh.follower.teeth
        or not 0.95 <= scale <= 1.05
        or not 0 < dt <= 0.05
        or not 0 < pitch_ps <= 500
        or not 0 < pitches <= 500
        or not np.isfinite([span, axial, load_pn_nm, pitch_ps, clock, scale]).all()
    ):
        raise ValueError("Invalid rotor dynamics")
    pa, pb = mesh.driver.period, mesh.follower.period
    load = load_pn_nm / EV_TO_PN_NM
    omega = math.copysign(pa / pitch_ps, load)
    desired = -omega * mesh.ratio
    inertia = mesh.follower.inertia * INERTIA_CONVERSION
    damping = abs(load / desired)
    ramp = pitch_ps if cold else 0.0
    end = pitch_ps * pitches + 0.5 * ramp
    n = math.ceil(end / dt)
    if not 1 <= n <= 5_000_000:
        raise ValueError("Invalid number of integration steps")
    dt = end / n
    decay = math.exp(-dt * damping / inertia)
    if phase is None:
        phase = initialize(mesh, span, axial, clock, 0 if cold else load, scale)
    if not abs(phase) <= 0.35:
        raise ValueError("Invalid initial phase")
    v = 0.0 if cold else desired
    beta0 = np.pi + pb * (0.5 + clock)
    alpha = 0.0
    beta = beta0 + pb * phase
    a, b = packing(mesh.driver.atoms), packing(mesh.follower.atoms)
    contact = kernel()
    pose = np.array([[0.0, beta, span, axial]], dtype=float)
    response = np.empty((1, 8), dtype=float)
    trace = np.empty((n + 1, len(COLUMNS)))
    useful = 0.0
    tb = 0.0
    reason = "completed"
    if fast:
        controls = np.array(
            [
                [
                    span,
                    axial,
                    scale,
                    beta0,
                    phase,
                    pa,
                    pb,
                    ramp,
                    omega,
                    dt,
                    inertia,
                    decay,
                    EV_PER_ANGSTROM_TO_NN,
                    v,
                ]
            ],
            dtype=float,
        )
        buffer = np.empty((n + 1, 11))
        length = integrator()(len(a), a, len(b), b, controls, n, buffer)
        if not 0 < length <= n + 1:
            raise ValueError("Fast integrator failed")
        trace = buffer[:length, :10].copy()
        useful = float(buffer[length - 1, 10])
        if abs(trace[-1, 4]) > 0.45:
            reason = "slipped"
        elif trace[-1, 8] < 0.62:
            reason = "collision"
        elif length != n + 1:
            raise ValueError("Early return from integrator")
    for i in range(0 if fast else n + 1):
        t = i * dt
        if t < ramp:
            alpha = omega * 0.5 * (t - ramp / math.pi * math.sin(math.pi * t / ramp))
        else:
            alpha = omega * (t - 0.5 * ramp)
        if i:
            v += 0.5 * dt * tb / inertia
            beta += 0.5 * dt * v
            useful += 0.5 * inertia * v * v * (1.0 - decay * decay)
            v *= decay
            beta += 0.5 * dt * v
        if not (math.isfinite(alpha) and math.isfinite(beta)):
            raise ValueError("Unstable integration")
        pose[0, :2] = alpha, beta
        if contact(len(a), a, len(b), b, 1, pose, scale, response):
            raise ValueError("Bad contact input")
        energy, fx, fy, fz, ta, tb, _, gap = response[0]
        if i:
            v += 0.5 * dt * tb / inertia
        error = (beta - beta0) / pb + alpha / pa
        trace[i] = (
            t,
            alpha,
            beta,
            v,
            error,
            energy,
            -ta,
            tb,
            gap,
            math.sqrt(fx * fx + fy * fy + fz * fz) * EV_PER_ANGSTROM_TO_NN,
        )
        if abs(error) > 0.45 or gap < 0.62:
            trace = trace[: i + 1].copy()
            reason = "slipped" if abs(error) > 0.45 else "collision"
            break

    # Work supplied to A evaluated on A's actual angle increments. Include any
    # depletion of the supplied initial mechanical energy in the denominator.
    time, drive, output, vel, error, energy, torque, _, gap, reaction = trace.T
    increments = np.diff(drive)
    net = float(np.dot(increments, (torque[1:] + torque[:-1]) / 2.0))
    positive = float(
        np.dot(
            np.abs(increments),
            np.maximum(0.0, np.sign(omega) * torque[1:])
            + np.maximum(0.0, np.sign(omega) * torque[:-1]),
        )
        / 2
    )
    delta = float(energy[-1] - energy[0] + 0.5 * inertia * (vel[-1] ** 2 - vel[0] ** 2))
    residual = net - useful - delta
    relative = abs(residual) / max(1e-8, positive, useful, abs(delta))
    supply = positive + max(0.0, -delta)
    measured = abs(float(drive[-1])) * mesh.ratio
    tracking = (
        float(-math.copysign(1, omega) * (output[-1] - output[0]) / measured)
        if measured > 0
        else 0.0
    )
    if not np.isfinite(trace).all():
        raise ValueError("Nonfinite motion")
    metrics = dict(
        mesh=mesh.key,
        span_angstrom=span,
        axial_angstrom=axial,
        clock=clock,
        load_pn_nm=load_pn_nm,
        pitch_ps=pitch_ps,
        dt_ps=dt,
        cold_start=cold,
        sigma_multiplier=scale,
        steps=len(trace) - 1,
        initial_phase_teeth=phase,
        requested_pitches=pitches,
        elapsed_ps=float(time[-1]),
        status=reason,
        ratio_fraction=tracking,
        peak_phase_teeth=float(np.abs(error).max()),
        phase_std_teeth=float(error.std()),
        min_r_over_sigma=float(gap.min()),
        peak_reaction_nn=float(reaction.max()),
        peak_motor_torque_pn_nm=float(np.abs(torque).max()) * EV_TO_PN_NM,
        rms_motor_torque_pn_nm=float(np.sqrt(np.mean(torque**2))) * EV_TO_PN_NM,
        positive_work_ev=positive,
        net_work_ev=net,
        load_work_ev=useful,
        delta_energy_ev=delta,
        energy_error_ev=residual,
        energy_error_fraction=relative,
        delivery_fraction=float(useful / supply)
        if supply > 1e-10 and reason == "completed" and relative < 0.02
        else None,
    )
    return Motion(trace, metrics)


def replay(sim, mesh, poses):
    """Re-evaluate rigid placements with all atoms and the pinned reactive potential."""
    if sim.field != "airebo":
        raise ValueError("Expected the hydrocarbon potential")
    poses = np.asarray(poses, dtype=float)
    if (
        poses.ndim != 2
        or poses.shape[1] != 4
        or not 1 <= len(poses) <= 10000
        or not np.isfinite(poses).all()
        or not np.allclose(poses[:, 2:], poses[0, 2:])
        or np.abs(poses).max() > 300
    ):
        raise ValueError("Need finite placements on fixed axes")
    # Translate to the midpoint. LAMMPS torque() references the mass center,
    # so add the moment of the resultant about the specified shaft axis.
    d, h = poses[0, 2:]
    first = mesh.place(poses[0])
    parts = tuple(a.shifted([-d / 2, 0.0, 0.0]) for a in first)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        separation = write_data(tmp, parts)
        script = (
            initialization(len(first[0]))
            + f"""variable fx equal fcm(sleeve,x)
variable fy equal fcm(sleeve,y)
variable fz equal fcm(sleeve,z)
variable ta equal torque(shaft,z)+(xcm(shaft,x)+{d / 2:.14g})*fcm(shaft,y)-xcm(shaft,y)*fcm(shaft,x)
variable tb equal torque(sleeve,z)+(xcm(sleeve,x)-{d / 2:.14g})*fcm(sleeve,y)-xcm(sleeve,y)*fcm(sleeve,x)
thermo_style custom step pe v_fx v_fy v_fz v_ta v_tb
thermo_modify norm no format float %.16g
run 0 post no
"""
        )
        for da, db in np.degrees(np.diff(poses[:, :2], axis=0)):
            script += f"""displace_atoms shaft rotate {-d / 2:.14g} 0 0 0 0 1 {da:.14g} units box
displace_atoms sleeve rotate {d / 2:.14g} 0 0 0 0 1 {db:.14g} units box
run 0 post no
"""
        script += f"displace_atoms shaft move 0 0 {separation} units box\nrun 0 post no\n"
        runs = tables(sim.run(tmp, script))
    if len(runs) != len(poses) + 1 or any(r.shape != (1, 7) for r in runs):
        raise ValueError("Incomplete AIREBO replay")
    out = np.stack([r[0, 1:] for r in runs[:-1]])
    out[:, 0] -= runs[-1][0, 1]
    return out
