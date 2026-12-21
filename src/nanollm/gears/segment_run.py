"""Run and resume one local time interval with the release-pinned force library."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.lammps import Simulator

from . import flexible, segment, stationary
from .flexible import State, System, Thermal


@dataclass(frozen=True)
class Plan:
    name: str
    dt_fs: float
    seed: int
    kelvin: int = 0
    heat_ps: float = 0.0
    duration_ps: float = 6.0
    gamma_per_ps: float = 10.0

    @property
    def dt(self):
        return self.dt_fs / 1000

    def steps(self, duration):
        n = round(duration / self.dt)
        if duration < 0 or not math.isclose(n * self.dt, duration, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError("Time interval must contain a whole number of steps")
        return n

    def __post_init__(self):
        if (
            not self.name.replace("-", "").isalnum()
            or self.seed <= 0
            or not 0.01 <= self.dt_fs <= 0.25
            or self.kelvin < 0
            or (self.kelvin > 0) != (self.heat_ps > 0)
            or not 0 < self.duration_ps <= 6
            or not 0 <= self.heat_ps <= 3
        ):
            raise ValueError("Invalid time step or test interval")


def checked(root, folder):
    data = json.loads((folder / "relaxed.json").read_bytes())
    src = folder / "relaxed.npz"
    recipe = data["recipe"]
    start = recipe["start_ps"]
    if (
        recipe != {**segment.inputs(root, start, Simulator.local()), "limit": recipe["limit"]}
        or not data["converged"]
        or digest(src) != data["sha256"]
    ):
        raise ValueError("Need a verified relaxed pose")
    frame = segment.from_pair(root, start)
    with np.load(src, allow_pickle=False) as file:
        x = file["positions"]
        if not np.array_equal(frame.fixed, file["mask"]) or not np.array_equal(
            frame.xyz[frame.fixed], x[frame.fixed]
        ):
            raise ValueError("Incorrect rotation constraints")
    return frame, x, data


def read(folder, label, prev, epoch):
    receipt = folder / f"{epoch:06d}.json"
    data = json.loads(receipt.read_bytes())
    path = receipt.with_suffix(".npz")
    if data["recipe"] != label or data["previous"] != prev or data["sha256"] != digest(path):
        raise ValueError("Trajectory checkpoint changed")
    with np.load(path, allow_pickle=False) as file:
        state = State(**data["state"], x=file["positions"], v=file["velocity"], f=file["forces"])
        curve = file["curve"]
    if state.step != epoch or curve.ndim != 2 or not np.isfinite(curve).all():
        raise ValueError("Unexpected time or incomplete trace")
    return state, curve, data, digest(receipt)


def save(folder, label, prev, state, values, record, rng):
    receipt = folder / f"{state.step:06d}.json"
    path = receipt.with_suffix(".npz")
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, positions=state.x, velocity=state.v, forces=state.f, curve=values)
    tmp.replace(path)
    scalar = {k: v for k, v in vars(state).items() if k not in ("x", "v", "f")}
    doc = dict(
        recipe=label,
        previous=prev,
        sha256=digest(path),
        state=scalar,
        observation=record,
        generator=rng.bit_generator.state if rng is not None else None,
    )
    atomic_json(receipt, doc)
    return digest(receipt)


def stage(folder, plan, frame, x, v, heat, engine, source, *, block_ps=0.1, limit=None):
    system = System(frame, engine.compute, plan.dt)
    length = plan.steps(plan.heat_ps if heat else plan.duration_ps)
    block = plan.steps(block_ps)
    columns = flexible.HEAT_COLUMNS if heat else flexible.COLUMNS
    if length < 1 or block < 1 or limit is not None and limit < 1:
        raise ValueError("No integration steps")
    bath = Thermal(frame, system, plan.kelvin, plan.gamma_per_ps, plan.seed) if heat else None
    rng = bath.rng if heat else None
    record = system.heat_observation if heat else system.observation
    recipe = dict(
        source=source,
        plan=asdict(plan),
        thermal_preparation=heat,
        columns=list(columns),
        steps=length,
        checkpoint_steps=block,
        source_sha256=digest(Path(__file__)),
        integrator_sha256=digest(Path(flexible.__file__)),
        numpy=np.__version__,
        support_inertia_ev_ps2=system.inertia,
        viscous_coefficient_ev_ps=system.drag,
    )
    recipe_file = folder / "recipe.json"
    if recipe_file.is_file() and json.loads(recipe_file.read_bytes()) != recipe:
        raise ValueError("Recipe changed")
    if not recipe_file.is_file():
        atomic_json(recipe_file, recipe)
    label = digest(recipe_file)
    prev = None
    if heat:
        state = system.initial(x, bath.scale * bath.draw())
    else:
        state = system.initial(x, v, frame.speed[1])
    values = [record(state)]
    restored = False
    checkpoints = 0
    for first in range(0, length, block):
        last = min(length, first + block)
        path = folder / f"{last:06d}.json"
        if path.is_file():
            state, curve, meta, prev = read(folder, label, prev, last)
            if len(curve) != last - first or not np.allclose(
                curve[-1], record(state), rtol=1e-11, atol=1e-10
            ):
                raise ValueError("Inconsistent checkpoint measurements")
            values.extend(curve)
            if heat:
                rng.bit_generator.state = meta["generator"]
            restored = True
            continue
        if restored:
            potential, forces = engine.compute(state.x)
            if abs(state.potential - potential) > 1e-5 or not np.allclose(
                state.f, forces, rtol=1e-6, atol=1e-6
            ):
                raise ValueError("Restart force does not match the saved geometry")
            restored = False
        tick = time.monotonic()
        for _ in range(first, last):
            if heat:
                system.heat(state, bath.decay, bath.sigma, bath.draw())
            else:
                system.advance(state)
            values.append(record(state))
        chunk = np.asarray(values[-(last - first) :], dtype=np.float64)
        if not np.isfinite(chunk).all():
            raise ValueError("Nonfinite segment")
        reading = segment.observe(frame, state.x, state.f)
        prev = save(folder, label, prev, state, chunk, reading, rng)
        checkpoints += 1
        print(
            folder.parent.name,
            plan.name,
            folder.name,
            f"{last}/{length}",
            round(time.monotonic() - tick, 2),
            "s",
            "temperature",
            round(values[-1][3 if heat else 14], 3),
            "energy residual",
            round(values[-1][5 if heat else 9], 7),
            "over cutoff",
            reading["over_cutoff"],
            flush=True,
        )
        if limit is not None and checkpoints >= limit and last != length:
            return None
    curve = np.asarray(values)
    if curve.shape != (length + 1, len(columns)) or not np.allclose(
        curve[:, 0], plan.dt * np.arange(length + 1)
    ):
        raise ValueError("Missing time measurements")
    trace = folder / "history.npy"
    tmp = trace.with_suffix(".partial.npy")
    np.save(tmp, curve, allow_pickle=False)
    tmp.replace(trace)
    finished = dict(recipe=label, last=prev, steps=length, trace=digest(trace))
    done = folder / "complete.json"
    if done.is_file() and json.loads(done.read_bytes()) != finished:
        raise ValueError("Changed final saved time series")
    atomic_json(done, finished)
    return state


def run(root, folder, plan, *, limit=None):
    frame, x, relaxed = checked(root, folder)
    work = folder / plan.name
    reference = digest(folder / "relaxed.json")
    with stationary.forces(Simulator.local(), frame.parts(x)) as engine:
        u, f = engine.compute(x)
        with np.load(folder / "relaxed.npz", allow_pickle=False) as src:
            if (
                not np.allclose(f, src["force"], atol=1e-6, rtol=1e-6)
                or abs(u - relaxed["after"]["potential_ev"]) > 1e-5
            ):
                raise ValueError("Force check at relaxed start failed")
        v = np.zeros_like(x)
        if plan.kelvin:
            hot = stage(work / "bath", plan, frame, x, v, True, engine, reference, limit=limit)
            if hot is None:
                return None
            x, v = hot.x, hot.v
            reference = digest(work / "bath/complete.json")
        return stage(work / "driven", plan, frame, x, v, False, engine, reference, limit=limit)
