"""A paired change of Hamiltonian on the same moving right-angle assembly."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.flexible import kinetic

from . import dynamics, forcecheck, launch, launch_data
from . import launch_checks as checks

PLAN = Path("configs/bevel-restart.json")
PIN = "f3a92dd2f5bc67ce2d9ac6a8c6cf065c4d67d35c63a32091b613f8fdc97e3b81"


def settings():
    if digest(PLAN) != PIN:
        raise ValueError("Changed restart plan")
    spec = json.loads(PLAN.read_bytes())
    if spec["force_check"] != forcecheck.PIN:
        raise ValueError("Changed force comparison")
    forcecheck.settings()
    return spec


@dataclass(frozen=True)
class Job:
    run: str
    model: str
    step_fs: float

    @property
    def name(self):
        return f"{self.run}-{self.model}-{round(self.step_fs * 1000)}as"

    @property
    def dt(self):
        return self.step_fs / 1000

    @property
    def steps(self):
        return launch.count(0.010, self.dt)


def jobs():
    cfg = settings()
    return [Job(r, m, t) for m in cfg["models"] for t in cfg["step_fs"] for r in cfg["runs"]]


def inputs(db, name):
    spec = settings()
    info = launch_data.find(db, name)
    if (
        name not in spec["runs"]
        or info["step_fs"] != 0.1
        or info["program"] != 59
        or info["load_pn_nm"] != (810 if name.endswith("forward") else -810)
    ):
        raise ValueError("Different launch request")
    frames = launch_data.read_frames(db, name)
    origin = next(frames)
    at = next(p for p in frames if p.time_ps == spec["restart_ps"])
    trace = launch_data.read_trace(db, name)
    columns = [trace[k][at.step : at.step + 101] for k in launch.COLUMNS]
    if (
        (origin.step, at.step) != (0, 10000)
        or columns[0][-1] != 1.01
        or columns[5][0] != at.energy_ev
    ):
        raise ValueError("Missing original time series")
    return dict(
        origin=origin.positions,
        x=at.positions,
        v=at.velocities,
        f=at.forces,
        reference=np.column_stack(columns),
    )


@dataclass(frozen=True)
class Field:
    """Store the original predictions, including individual neural charges."""

    energy: np.ndarray
    force: np.ndarray
    charge: np.ndarray

    def validate(self, model):
        if model == "ensemble":
            f, q = self.force.astype("f4"), self.charge.astype("f4")
            forcecheck.validate(self.energy, f, q)
            if not np.array_equal(f, self.force) or not np.array_equal(q, self.charge):
                raise ValueError("Unexpected member precision")
        elif model == "airebo":
            if (
                self.energy.shape != (1,)
                or self.force.shape != (1, launch_data.N, 3)
                or self.charge.shape != (0,)
                or not np.isfinite(self.energy).all()
                or not np.isfinite(self.force).all()
            ):
                raise ValueError("Invalid classical forces")
        else:
            raise ValueError("Unknown force field")
        return self

    @classmethod
    def classical(cls, energy, force):
        return cls(np.array([energy]), force[None].copy(), np.empty(0)).validate("airebo")

    @classmethod
    def learned(cls, energy, force, charge):
        forcecheck.validate(energy, force, charge)
        return cls(energy, force.astype("f8"), charge.astype("f8"))

    def average(self):
        return float(self.energy.mean(dtype=np.float64)), self.force.mean(axis=0, dtype=np.float64)


def begin(system, data, field):
    if set(data) != {"origin", "x", "v", "f", "reference"} or data["reference"].shape != (
        101,
        len(launch.COLUMNS),
    ):
        raise ValueError("Missing start state")
    ref = checks.trace_columns(data["reference"])
    if not np.array_equal(system.origin, data["origin"]) or system.stride <= launch.count(
        0.01, system.dt
    ):
        raise ValueError("Wrong origin or controller interval")
    checks.same(ref["time_ps"], 1.0 + np.arange(101) * 1.0e-4, 1.0e-13, "start times")
    measured = ref["command_ev"][0]
    command = system.drive.command(system.trial, 1.0, ref["drive_rad_ps"][0])
    checks.same(ref["command_ev"], command, 1e-13, "restarted command")
    angle = np.array([ref[k][0] for k in ("drive_rad", "output_rad")])
    rate = np.array([ref[k][0] for k in ("drive_rad_ps", "output_rad_ps")])
    e, f = field.average()
    x, v = data["x"].copy(), data["v"].copy()
    start = launch.State(
        0, x, v, f, e, angle, rate, e + kinetic(system.mass, v), command=float(measured)
    )
    observed = checks.readouts(system, start)
    checks.same(observed[17:], data["reference"][0, 17:], 1e-11, "rim at switch")
    checks.same(observed[6], ref["kinetic_ev"][0], 1e-10, "starting kinetic energy")
    if len(field.energy) == 1:
        checks.same(e, ref["potential_ev"][0], 2e-6, "reloaded AIREBO energy")
        checks.same(f, data["f"], 2e-6, "reloaded AIREBO force")
    return start


def compare_step(system, state, trace_row, stored):
    """Independently recover both shaft readouts from the Cartesian arrays."""
    if np.shape(trace_row) != (len(launch.COLUMNS),) or set(stored) != {"x", "v", "angle", "rate"}:
        raise ValueError("Malformed saved state")
    for k in stored:
        value = getattr(state, k)
        if value.shape != stored[k].shape:
            raise ValueError("Changed state shape")
        checks.same(value, stored[k], 2e-11, "step " + k)
    checks.same(checks.readouts(system, state), trace_row, 2e-8, "Cartesian check")
    checks.same(system.row(state), trace_row, 2e-8, "state check")


def compare_original(job, trace, data):
    if job.model != "airebo" or job.step_fs != 0.1:
        raise ValueError("Only the original AIREBO timestep has a reference")
    ref = data["reference"][: len(trace)].copy()
    if ref.shape != trace.shape or len(trace) == 0:
        raise ValueError("Changed original sampling")
    # The restart uses its own time, energy and work origins.
    ref[:, [0, 7, 8, 9, 10, 11]] -= ref[0, [0, 7, 8, 9, 10, 11]]
    return {
        k: float(d)
        for k, d in zip(launch.COLUMNS, np.max(np.abs(trace - ref), axis=0), strict=True)
    }


def moments(system, x, field):
    """Evaluate the two shaft reactions in each potential on one common pose."""
    return (
        np.asarray([[end.torque(x, f) for end in system.ends] for f in field.force])
        * dynamics.TORQUE
    )


def mass_rms(system, a, b):
    """RMS magnitude of a three-vector difference on free sites, weighted by mass."""
    free = ~system.fixed
    w = system.mass[free]
    return float(np.sqrt(np.average(np.sum((a[free] - b[free]) ** 2, axis=1), weights=w)))
