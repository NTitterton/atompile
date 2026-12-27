"""Resume the moving bevel gears with either original or averaged neural forces."""

from __future__ import annotations

import argparse
import shutil
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import bevel_forces
import bevel_launch as base
import numpy as np

from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.bevel import forcecheck, geometry, restart
from nanollm.bevel import launch_checks as ck
from nanollm.gears.tournament import fingerprint, save

ROOT = Path("runs/bevel-restart")
DATA = Path("artifacts/experiments/bevel-launch")


def source_tag():
    return dict(
        plan=restart.PIN,
        launch=base.PIN,
        restart=digest(Path(restart.__file__)),
        runner=digest(Path(__file__)),
        scripts=base.sources(),
    )


def prepare(root, folder, pin, *, verify):
    db = Snapshot(folder, sha256=pin)
    for name in restart.settings()["runs"]:
        data = restart.inputs(db, name)
        path = root / "starts" / (name + ".json")
        spec = dict(launch_sha256=pin, run=name, plan=restart.PIN)
        if not verify and not path.exists():
            base.put(path, spec, data)
        info, key, stored = base.get(path)
        if (
            info != spec
            or stored.keys() != data.keys()
            or any(not np.array_equal(stored[k], v) for k, v in data.items())
        ):
            raise ValueError("Start does not match the trajectory in Bevel Launch")
        print(name, key, flush=True)


def start(root, job):
    cfg = base.settings()
    if job not in restart.jobs() or restart.settings()["launch"] != base.PIN:
        raise ValueError("Different branch")
    source = next(j for j in base.schedule(cfg) if j.name == job.run)
    spec, key, data = base.get(root / "starts" / (job.run + ".json"))
    if spec["plan"] != restart.PIN or spec["run"] != job.run:
        raise ValueError("Changed initial trajectory")
    design, cmd = base.parts(cfg, source.program)
    q = cfg["duty"]
    request = base.d.Run(q["pitch_ps"], source.load, False, q["rigid_step_fs"] / 1000)
    system = base.launch.System(data["origin"], design, request, cmd, job.dt)
    return key, system, data


@contextmanager
def calculator(model, x, check):
    if model == "ensemble":
        from nanollm.bevel import force_cpu

        receipt = bevel_forces.identity(check)
        if receipt["engine"] != force_cpu.provenance():
            raise ValueError("Changed arithmetic since the force checks")
        model = force_cpu.Predictor()
        numbers = geometry.assembly().numbers
        yield receipt, lambda xyz: restart.Field.learned(*model(xyz.copy(), numbers))
    elif model == "airebo":
        with base.stationary.forces(base.lammps.Simulator.local(), base.elastic.parts(x)) as engine:
            if engine.version != base.read(base.FLEX)["version_lammps"]:
                raise ValueError("Changed LAMMPS version")
            receipt = dict(host=base.host(), potential=base.lammps.POTENTIAL_SHA256)
            yield receipt, lambda xyz: restart.Field.classical(*engine.compute(xyz))
    else:
        raise ValueError("Unknown calculator")


def read(path, model, header):
    info, key, arrays = base.get(path)
    if info != header:
        raise ValueError("Broken trajectory chain")
    field = restart.Field(*(arrays.pop(k) for k in ("energy", "force", "charge"))).validate(model)
    return field, key, arrays.pop("row"), arrays


def advance(system, data, state, evaluate):
    if state is None:
        field = evaluate(data["x"])
        return restart.begin(system, data, field), field
    seen = []

    def force(x):
        seen.append(evaluate(x))
        return seen[-1].average()

    system.advance(state, force)
    (field,) = seen
    return state, field


def record(state, field, row):
    return dict(
        x=state.x,
        v=state.v,
        angle=state.angle,
        rate=state.rate,
        row=row,
        energy=field.energy,
        force=field.force,
        charge=field.charge,
    )


def walk(root, job, *, engine=None, receipt=None, limit=None, reserve=0):
    """Replay every kick and drift. Only call the engine on a missing force record."""
    key, system, data = start(root, job)
    path = root / job.name
    save_path = path / "run.json"
    writing = engine is not None
    if writing:
        if receipt is None:
            raise ValueError("Missing calculator identity")
        save(save_path, dict(source=source_tag(), engine=receipt, start=key, job=asdict(job)))
    recipe = base.read(save_path)
    if recipe != dict(source=source_tag(), engine=recipe["engine"], start=key, job=asdict(job)):
        raise ValueError("Wrong starting state, branch or integration build")
    previous = fingerprint(recipe)
    rows = []
    state = None
    written = 0
    for k in range(job.steps + 1):
        p = path / f"{k:03d}.json"
        header = dict(step=k, previous=previous)
        if writing and not p.exists():
            if written == limit:
                return
            if shutil.disk_usage(root).free < reserve + 5_000_000:
                raise ValueError("Insufficient storage for another frame")
            state, new = advance(system, data, state, engine)
            system.check(state, spinning=True)
            row = np.asarray(system.row(state))
            base.put(p, header, record(state, new, row))
            written += 1
            if k % 5 == 0:
                print(job.name, k, job.steps, "residual", row[11], flush=True)
            field, previous, row, stored = read(p, job.model, header)
            if any(not np.array_equal(getattr(new, n), getattr(field, n)) for n in vars(field)):
                raise ValueError("Failed to save a field")
        else:
            field, previous, row, stored = read(p, job.model, header)
            state, _ = advance(system, data, state, lambda xyz, field=field: field)
        if state.step != k:
            raise ValueError("Wrong elapsed time")
        restart.compare_step(system, state, row, stored)
        rows.append(row)
        yield system, state, field, row, stored, previous
    if len(list(path.glob("[0-9]*.json"))) != len(rows) or len(list(path.glob("*.npz"))) != len(
        rows
    ):
        raise ValueError("Unexpected force files")
    ck.check_trace(system, np.asarray(rows), False)
    complete = dict(last=previous, trace=ck.hash_arrays(np.asarray(rows)), count=len(rows))
    proof = path / "complete.json"
    if writing:
        save(proof, complete)
    if base.read(proof) != complete:
        raise ValueError("Incomplete or modified branch")


def run(root, job, check, *, limit, reserve):
    with base.claim(root / job.name) as ours:
        if not ours:
            raise ValueError("Branch already in use")
        _, _, data = start(root, job)
        with calculator(job.model, data["x"], check) as (meta, fn):
            for _ in walk(root, job, engine=fn, receipt=meta, limit=limit, reserve=reserve):
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "verify", "inputs"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--sha256")
    parser.add_argument("--check", type=Path, default=forcecheck.CALIBRATION)
    parser.add_argument("--name")
    parser.add_argument("--model", choices=("airebo", "ensemble"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reserve-gb", type=float, default=10)
    a = parser.parse_args()
    jobs = [
        j
        for j in restart.jobs()
        if (not a.name or j.name == a.name) and (not a.model or j.model == a.model)
    ]
    if (
        not jobs
        or not 0 <= a.reserve_gb <= 100_000
        or a.limit is not None
        and (a.action != "run" or len(jobs) != 1 or not 1 <= a.limit <= jobs[0].steps + 1)
    ):
        parser.error("Invalid filter, step count or disk reserve")
    if a.action in ("prepare", "inputs"):
        if not a.sha256 or a.name or a.model:
            parser.error("Supply the launch receipt for both signs")
        prepare(a.root, a.data, a.sha256, verify=a.action == "inputs")
        return
    if a.action == "run" and not a.model:
        parser.error("Choose one force implementation")
    for j in jobs:
        if a.action == "run":
            run(a.root, j, a.check, limit=a.limit, reserve=a.reserve_gb * 1e9)
        else:
            for _ in walk(a.root, j):
                pass
            print(j.name, "checked", flush=True)


if __name__ == "__main__":
    main()
