"""Couple the original thermal preparation and two refinements using matched bath kicks."""

from __future__ import annotations

import argparse
import math
import shutil
from collections import deque
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import bevel_launch as launch
import launch_audit as audit
import numpy as np

from atompile.fetch import digest
from nanollm.bevel import launch as motion
from nanollm.bevel import launch_checks as ck
from nanollm.bevel.launch_metrics import temperature
from nanollm.gears.tournament import fingerprint, save

PLAN = Path("configs/bevel-bath.json")
PIN = "8e9fd33dc6e3124c6fbfa6b76487d2a1ca5c3054f58e3fba981fdcaefa05d3ff"
ROOT = Path("runs/bevel-bath")
OUT = Path("reports/bevel-bath.json")


class CoupledNoise:
    """Split each standardized OU increment while retaining its exact parent sample."""

    def __init__(self, seed, block, levels, step, friction, tag):
        if levels not in (0, 1, 2) or not 0 < step < 1 or not 0 < friction <= 50:
            raise ValueError("Unexpected bath coupling")
        self.root = np.random.default_rng([seed, block])
        self.stages = [
            (math.exp(-friction * step / 2**j), np.random.default_rng([seed, block, tag, j]))
            for j in range(1, levels + 1)
        ]
        self.pending = deque()
        self.count = 0
        self.error = 0.0

    def standard_normal(self, shape):
        if not self.pending:
            z = self.root.standard_normal(shape)
            self.count += 1
            self.pending.append(z)
            for c, g in self.stages:
                norm = math.hypot(c, 1.0)
                for _ in range(len(self.pending)):
                    parent = self.pending.popleft()
                    bridge = g.standard_normal(shape)
                    a = (c * parent + bridge) / norm
                    b = (parent - c * bridge) / norm
                    err = float(np.max(np.abs((c * a + b) / norm - parent)))
                    self.error = max(self.error, err)
                    self.pending.extend((a, b))
        return self.pending.popleft()


def settings():
    cfg = launch.settings()
    spec = launch.read(PLAN)
    if (
        digest(PLAN) != PIN
        or spec["origin"] != launch.PIN
        or cfg["heating"]["friction_per_ps"] != spec["friction_per_ps"]
    ):
        raise ValueError("Changed preparation")
    return cfg, spec, fingerprint(launch.spec(cfg))


def modified(cfg, job, level):
    """Change just the timestep and number of integration steps per saved block."""
    if not job.seed or level not in (0, 1, 2):
        raise ValueError("Expected a seeded warming")
    cfg = deepcopy(cfg)
    q = next(q for q in cfg["setups"] if q["name"] == job.preparation)
    q["step_fs"] /= 2**level
    return cfg, replace(job, count=job.count * 2**level)


def run_block(system, state, cfg, job, level, k, spec):
    with launch.stationary.forces(
        launch.lammps.Simulator.local(), launch.elastic.parts(state.x)
    ) as engine:
        if engine.version != launch.read(launch.FLEX)["version_lammps"]:
            raise ValueError("Different force model")
        e, f = engine.compute(state.x)
        ret = [float(abs(e - state.potential)), float(abs(f - state.f).max())]
        if max(ret) > 2e-6:
            raise ValueError("Restart energy or force changed")
        if not job.heat:
            return launch.step(system, state, engine.compute, cfg, job, k), ret, None
        h = cfg["heating"]
        gamma = h["friction_per_ps"]
        bath = motion.Bath(system, job.seed, k, h["temperature_k"], gamma)
        noise = CoupledNoise(job.seed, k, level, spec["step_fs"] / 1000, gamma, spec["bridge_seed"])
        bath.rng = noise
        z = np.empty((job.count, len(motion.COLUMNS)))
        for row in z:
            bath.advance(state, engine.compute)
            row[:] = system.row(state)
        if (
            not np.isfinite(z).all()
            or noise.pending
            or noise.count * 2**level != job.count
            or noise.error > 1e-12
        ):
            raise ValueError("Unexpected thermal increments")
        system.check(state, spinning=False)
        return z, ret, noise.error


def control(base, cfg, spec, parent, *, run):
    job = next(j for j in launch.schedule(cfg) if j.name == "center-warm-a-heat")
    path = ROOT / "control.json"
    info, receipt, expected = launch.get(launch.block_path(base, job, 1))
    if run and not path.exists():
        s, state, _, _ = launch.start(cfg, base, job, parent, native=True)
        z, _, err = run_block(s, state, cfg, job, 0, 1, spec)
        if err != 0 or state.step != job.count:
            raise ValueError("Uncoupled control changed")
        launch.save_state(
            path, dict(plan=PIN, source=receipt, script=digest(Path(__file__))), state, z
        )
    meta, key, arrays = launch.get(path)
    if (
        meta != dict(plan=PIN, source=receipt, script=digest(Path(__file__)), state=info["state"])
        or expected.keys() != arrays.keys()
        or any(not np.array_equal(expected[k], arrays[k]) for k in arrays)
    ):
        raise ValueError("Original bath failed on replay")
    return dict(replayed=key, source=receipt, steps=job.count)


def properties(s, trace, heat, state):
    ck.check_trace(s, trace, heat)
    r = ck.trace_columns(trace)
    info = dict(
        steps=len(trace) - 1,
        trace=ck.hash_arrays(trace),
        initial_ev=float(r["potential_ev"][0] + r["kinetic_ev"][0]),
        final_ev=float(r["potential_ev"][-1] + r["kinetic_ev"][-1]),
        heat_ev=state.bath,
        peak_residual_ev=float(abs(r["residual_ev"]).max()),
        residual_ev=float(r["residual_ev"][-1]),
    )
    if heat:
        info["temperature_k"] = temperature(s, state.v)
    else:
        info["input_speed"] = float(r["drive_rad_ps"][-1] / s.trial.omega)
        info["rim_speed"] = float(r["drive_rim_rad_ps"][-1] / s.trial.omega)
        info["next_level"] = float(r["command_ev"][-1] * launch.d.TORQUE / s.trial.load)
    return info


def collect(folder, base, cfg, spec, parent, source, level, *, run, reserve, hot=None):
    cfg, job = modified(cfg, source, level)
    n = (
        job.blocks
        if job.heat
        else motion.count(spec["diagnostic_ps"], cfg["duty"]["checkpoint_ps"])
    )
    s, arrays, meta, previous = launch.origin(cfg, base, job, parent, native=run)
    if not job.heat:
        previous, warmed = hot
        state = s.start(warmed.x, warmed.v, warmed.potential, warmed.f, spinning=True)
    else:
        state = s.start(
            s.origin,
            np.zeros_like(s.origin),
            meta["minimization"]["final_ev"],
            arrays["final_force"],
            spinning=False,
        )
    initial = deepcopy(state)
    des, _ = launch.parts(
        cfg,
        job.program
        if not job.heat
        else next(p["id"] for p in cfg["programs"] if p["assembly"] == job.assembly),
    )
    z = []
    checks = []
    for k in range(n + 1):
        path = (
            folder / job.name / f"h{level}" / f"{k:03d}.json"
            if level
            else launch.block_path(base, source, k)
        )
        header = dict(
            plan=PIN if level else parent,
            job=asdict(job),
            build=meta["build"],
            block=k,
            previous=previous,
        )
        if level:
            header.update(script=digest(Path(__file__)), source=parent)
        if level and run and not path.exists():
            if shutil.disk_usage(folder).free < reserve * 1e9 + 25e6:
                raise ValueError("Insufficient reserve")
            if k == 0:
                trace, err, bridge = np.asarray([s.row(state)]), None, None
            else:
                trace, err, bridge = run_block(s, state, cfg, job, level, k, spec)
            launch.save_state(
                path, dict(**header, reload_error=err, coupling_error=bridge), state, trace
            )
        info, key, data = launch.get(path)
        state = launch.unpack(info, data)
        err = info["reload_error"]
        if level:
            bridge = info.get("coupling_error")
            if (k and job.heat and (bridge is None or not 0 <= bridge <= 1e-12)) or (
                (not k or not job.heat) and bridge is not None
            ):
                raise ValueError("Unmatched random kicks")
            header.update(coupling_error=bridge)
        if (
            info != dict(**header, reload_error=err, state=info["state"])
            or state.step != k * job.count
            or data["trace"].shape != (job.count if k else 1, len(motion.COLUMNS))
            or (not k and err is not None)
            or (k and (len(err) != 2 or not all(0 <= v <= 2e-6 for v in err)))
        ):
            raise ValueError("Incomplete refinement")
        if k == 0:
            ck.check_start(s, state, initial)
        if run:
            s.check(state, spinning=not job.heat)
        checks.append(dict(record=key, **ck.check_state(s, state, data["trace"], design=des)))
        z.append(data["trace"])
        previous = key
        print(job.name, level, k, "/", n, flush=True)
    summary = properties(s, np.concatenate(z), job.heat, state)
    summary.update(step_fs=1000 * s.dt, frames=checks)
    return summary, (previous, state), ~s.fixed


def compute(base, mode, only, reserve):
    cfg, spec, parent = settings()
    jobs = launch.schedule(cfg)
    run = mode != "verify"
    proof = control(base, cfg, spec, parent, run=run)
    if mode == "control":
        return proof
    groups = {}
    for job in jobs:
        if not job.heat or (only and only != job.name):
            continue
        trials = []
        states = []
        for level in spec["halvings"]:
            heat, pair, free = collect(
                ROOT, base, cfg, spec, parent, job, level, run=run, reserve=reserve
            )
            states.append(pair[1].x[free])
            item = dict(heat=heat)
            source = next(
                (
                    j
                    for j in jobs
                    if j.seed == job.seed
                    and j.assembly == job.assembly
                    and j.program == spec["program"]
                    and j.load == spec["load_pn_nm"]
                ),
                None,
            )
            if source:
                item["launch"] = collect(
                    ROOT, base, cfg, spec, parent, source, level, run=run, reserve=reserve, hot=pair
                )[0]
            trials.append(item)
        groups[job.name] = dict(
            records=trials,
            free_sites=int(free.sum()),
            rms_separation_angstrom=[
                float(np.sqrt(np.mean(np.sum((q - states[-1]) ** 2, axis=1)))) for q in states[:-1]
            ],
        )
    if not groups or not only and len(groups) != 6:
        raise ValueError("Missing heating histories")
    return dict(
        plan=PIN,
        parent=parent,
        script=digest(Path(__file__)),
        control=proof,
        groups=groups,
        median_peak_residual_ev=[
            median(g["records"][i]["heat"]["peak_residual_ev"] for g in groups.values())
            for i in range(3)
        ],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("control", "run", "verify"))
    cli.add_argument("--original", type=Path, default=launch.ROOT)
    cli.add_argument("--only", help="One preparation by name, for a partial run")
    cli.add_argument("--reserve-gb", type=float, default=10)
    a = cli.parse_args()
    if not math.isfinite(a.reserve_gb) or a.reserve_gb < 0 or a.only and a.command != "run":
        cli.error("Invalid reserve or subset")
    if a.command == "verify":
        value = compute(a.original, a.command, a.only, a.reserve_gb)
        if not audit.close(launch.read(OUT), value):
            raise ValueError("Different thermal check")
    else:
        with launch.claim(ROOT) as ok:
            if not ok:
                raise RuntimeError("Another refinement is active")
            value = compute(a.original, a.command, a.only, a.reserve_gb)
        if a.command == "control":
            print(value)
            return
        if a.only:
            return
        save(OUT, value)
    print(OUT, digest(OUT), value["median_peak_residual_ev"])


if __name__ == "__main__":
    main()
