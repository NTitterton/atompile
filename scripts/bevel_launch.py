"""Schedule short mobile-atom launches and keep restartable quarter-picosecond blocks."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import bevel_control as control
import numpy as np
import scipy

from atompile.fetch import atomic_json, digest
from nanollm import lammps
from nanollm.bevel import dynamics as d
from nanollm.bevel import elastic, geometry, launch, motor, study
from nanollm.gears import flexible, stationary
from nanollm.gears.tournament import fingerprint

PLAN = Path("configs/bevel-launch.json")
PIN = "45a65db4d47df2e0042ffe77ab56fad28840763ef844fb9474f724a3b9f42c93"
FLEX = Path("configs/bevel-flex.json")
SELECTION = Path("reports/bevel-control-validation.json")
ROOT = Path("runs/bevel-launch")


@dataclass(frozen=True)
class Job:
    assembly: str
    preparation: str
    program: int
    load: int
    blocks: int
    count: int
    seed: int | None

    @property
    def name(self):
        return (
            f"{self.assembly}-{self.preparation}-heat"
            if self.heat
            else f"p{self.program}-{self.preparation}-{'forward' if self.load > 0 else 'reverse'}"
        )

    @property
    def heat(self):
        return self.program == -1


def read(p):
    return json.loads(p.read_bytes())


def settings():
    cfg = read(PLAN)
    c, m, base = control.settings()
    if (
        digest(PLAN) != PIN
        or cfg["control"] != control.PIN
        or cfg["decision"] != digest(SELECTION)
        or cfg["relaxation"] != digest(FLEX)
    ):
        raise ValueError("Changed experiment inputs")
    selected = read(SELECTION)
    catalog = control.catalog(c, m, base)
    shared = cfg["shared"]
    for p in cfg["programs"]:
        drawing, command = parts(cfg, p["id"])
        index, previous = catalog[p["id"]]
        if (
            selected["roles"][p["role"]] != p["id"]
            or command != previous
            or drawing != study.candidate(base, index, [0.0, 0.0, 0.0, shared["phase_teeth"]])
        ):
            raise ValueError("The mounting or feedback does not match qualification")
    if read(FLEX)["potential"] != lammps.POTENTIAL_SHA256:
        raise ValueError("Changed interaction law")
    return cfg


def parts(cfg, i):
    p = next(p for p in cfg["programs"] if p["id"] == i)
    mount = cfg["assemblies"][p["assembly"]]
    a = cfg["shared"]
    drawing = d.Design(
        geometry.Mount(mount["drive"], mount["output"], a["lateral_angstrom"]),
        a["phase_teeth"],
        a["drive_tube_turns"],
        a["output_tube_turns"],
    )
    command = motor.Motor(a["bias"], p["gain"], a["limit"], a["inertia"], a["interval_ps"])
    return drawing, command


def schedule(cfg):
    q = cfg["duty"]
    jobs = []

    def one(key, setup, i, load):
        length = cfg["heating"]["duration_ps"] if i == -1 else q["duration_ps"]
        return Job(
            key,
            setup["name"],
            i,
            load,
            launch.count(length, q["checkpoint_ps"]),
            launch.count(q["checkpoint_ps"], setup["step_fs"] / 1000),
            setup.get("seed"),
        )

    for a, setup in product(cfg["assemblies"], cfg["setups"]):
        if "seed" in setup:
            jobs.append(one(a, setup, -1, 0))
    for setup, p, load in product(cfg["setups"], cfg["programs"], q["load_pn_nm"]):
        jobs.append(one(p["assembly"], setup, p["id"], load))
    if len({j.name for j in jobs}) != len(jobs):
        raise ValueError("Repeated experiment")
    return jobs


def sources():
    files = [
        Path(__file__),
        *(
            Path(x.__file__)
            for x in (
                launch,
                elastic,
                motor,
                d,
                geometry,
                lammps,
                flexible,
                stationary,
                control,
                study,
            )
        ),
    ]
    return {p.name: digest(p) for p in files}


def spec(cfg):
    return dict(
        protocol=PIN,
        sources=sources(),
        order=[asdict(j) for j in schedule(cfg)],
        columns=list(launch.COLUMNS),
        potential=lammps.POTENTIAL_SHA256,
    )


def host():
    lammps.Simulator.local()
    return dict(
        machine=platform.machine(),
        system=platform.system(),
        version=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        library=digest(stationary.SHARED),
    )


@contextmanager
def claim(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def put(path, info, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    out = path.with_suffix(".npz")
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    stamp = dict(info=info, data=digest(out))
    atomic_json(path, dict(**stamp, sha256=fingerprint(stamp)))


def get(path, *, data=True):
    record = read(path)
    atom = path.with_suffix(".npz")
    stamp = dict(info=record["info"], data=record["data"])
    if (
        record != {**stamp, "sha256": fingerprint(stamp)}
        or atom.is_symlink()
        or digest(atom) != stamp["data"]
    ):
        raise ValueError(f"Changed block {path}")
    if not data:
        return stamp["info"], record["sha256"]
    with np.load(atom, allow_pickle=False) as z:
        arrays = dict(z)
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Unexpected state representation")
    return stamp["info"], record["sha256"], arrays


def seed_path(root, a):
    return root / "relaxed" / (a + ".json")


def ready(cfg, root, a, tag):
    path = seed_path(root, a)
    p = next(p for p in cfg["programs"] if p["assembly"] == a)
    des, _ = parts(cfg, p["id"])
    x = des.positions()
    if path.exists():
        info, _, arrays = get(path)
        if (
            info["assembly"] != a
            or info["plan"] != tag
            or info["build"] != host()
            or not np.array_equal(arrays["start"], x)
        ):
            raise ValueError("Changed initial mounting")
        return
    relaxation = read(FLEX)
    mask = cfg["shared"]["support"]
    for_raw = elastic.inspect(x, relaxation["replay"]["min_r_over_sigma"])
    if for_raw["excluded"]:
        raise ValueError("Initial mounting outside the contact limits")
    stats, arrays = elastic.solve(x, mask, relaxation)
    final = elastic.inspect(arrays["relaxed"], relaxation["replay"]["min_r_over_sigma"])
    if (
        final["excluded"]
        or not stats["solver"]["converged"]
        or stats["repeat"]["force_error_ev_a"] > 2e-6
        or stats["repeat"]["energy_error_ev"] > 2e-6
    ):
        raise ValueError("Check the initial minimization before starting")
    info = dict(
        plan=tag,
        assembly=a,
        design=asdict(des),
        build=host(),
        initial=for_raw,
        settled=final,
        minimization=stats,
    )
    put(path, info, arrays)
    print(a, stats["solver"]["iterations"], stats["solver"]["residual_fnorm_ev_a"], flush=True)


def origin(cfg, root, job, tag, *, native):
    info, key, arrays = get(seed_path(root, job.assembly))
    if (
        info["plan"] != tag
        or info["assembly"] != job.assembly
        or (native and info["build"] != host())
    ):
        raise ValueError("Incompatible relaxed mounting")
    idx = (
        job.program
        if not job.heat
        else next(p["id"] for p in cfg["programs"] if p["assembly"] == job.assembly)
    )
    des, cmd = parts(cfg, idx)
    if info["design"] != asdict(des):
        raise ValueError("Different program geometry")
    duty = cfg["duty"]
    trial = d.Run(
        duty["pitch_ps"], job.load or duty["load_pn_nm"][0], False, duty["rigid_step_fs"] / 1000
    )
    dt = next(p["step_fs"] for p in cfg["setups"] if p["name"] == job.preparation) / 1000
    system = launch.System(arrays["relaxed"], des, trial, cmd, dt)
    return system, arrays, info, key


def block_path(root, j, k):
    return root / j.name / f"{k:03d}.json"


def save_state(path, meta, state, trace):
    record = vars(state).copy()
    arrays = {k: record.pop(k) for k in ("x", "v", "f", "angle", "rate")}
    put(path, {**meta, "state": record}, dict(**arrays, trace=trace))


def unpack(info, arrays):
    if arrays.keys() != {"x", "v", "f", "angle", "rate", "trace"}:
        raise ValueError("Missing state data")
    return launch.State(**info["state"], **{k: v for k, v in arrays.items() if k != "trace"})


def start(cfg, root, j, tag, *, native):
    system, arrays, info, key = origin(cfg, root, j, tag, native=native)
    if j.seed and not j.heat:
        bath = next(
            x for x in schedule(cfg) if x.heat and x.assembly == j.assembly and x.seed == j.seed
        )
        record, key, data = get(block_path(root, bath, bath.blocks))
        hot = unpack(record, data)
        if (
            record["plan"] != tag
            or record["job"] != asdict(bath)
            or record["block"] != bath.blocks
            or hot.step != bath.blocks * bath.count
            or record["build"] != info["build"]
        ):
            raise ValueError("Different heat preparation")
        system.check(hot, spinning=False)
        state = system.start(hot.x, hot.v, hot.potential, hot.f, spinning=True)
    else:
        state = system.start(
            system.origin,
            np.zeros_like(system.origin),
            info["minimization"]["final_ev"],
            arrays["final_force"],
            spinning=not j.heat,
        )
    return system, state, key, info["build"]


def step(system, state, compute, cfg, j, k):
    if j.heat:
        h = cfg["heating"]
        advance = launch.Bath(system, j.seed, k, h["temperature_k"], h["friction_per_ps"]).advance
    else:
        advance = system.advance
    trace = np.empty((j.count, len(launch.COLUMNS)))
    for row in trace:
        advance(state, compute)
        row[:] = system.row(state)
    if not np.isfinite(trace).all():
        raise ValueError("Non-finite transition")
    system.check(state, spinning=not j.heat)
    return trace


def integrate(cfg, system, j, state, k):
    with stationary.forces(lammps.Simulator.local(), elastic.parts(state.x)) as engine:
        if engine.version != read(FLEX)["version_lammps"]:
            raise ValueError("Different LAMMPS version")
        energy, forces = engine.compute(state.x)
        errors = [float(abs(energy - state.potential)), float(abs(forces - state.f).max())]
        if max(errors) > 2e-6:
            raise ValueError("Changed energy or force at a block boundary")
        trace = step(system, state, engine.compute, cfg, j, k)
    return trace, errors


def run_job(cfg, root, j, tag, limit=None):
    system, state, previous, build = start(cfg, root, j, tag, native=True)
    done = 0
    for k in range(j.blocks + 1):
        path = block_path(root, j, k)
        header = dict(plan=tag, job=asdict(j), build=build, block=k, previous=previous)
        if not path.exists():
            if k == 0:
                trace = np.array([system.row(state)])
                errors = None
            else:
                trace, errors = integrate(cfg, system, j, state, k)
                done += 1
            save_state(path, dict(header, reload_error=errors), state, trace)
            print(j.name, k, j.blocks, f"{trace[-1, 0]:.3f} ps", flush=True)
        info, previous, arrays = get(path)
        if any(info[k] != v for k, v in header.items()):
            raise ValueError("Changed run or predecessor")
        state = unpack(info, arrays)
        system.check(state, spinning=not j.heat)
        if state.step != k * j.count or not np.array_equal(system.row(state), arrays["trace"][-1]):
            raise ValueError("Inconsistent continuation")
        if limit and done >= limit:
            break


def operate(cfg, root, stage, *, name=None, limit=None):
    desc = spec(cfg)
    tag = fingerprint(desc)
    jobs = schedule(cfg)
    if stage == "plan":
        print(tag, len(jobs), sum(j.blocks * j.count for j in jobs))
        return
    if stage == "relax":
        if name and name not in cfg["assemblies"]:
            raise ValueError("Unknown assembly")
        for a in cfg["assemblies"]:
            if not name or name == a:
                with claim(root / "locks" / a) as ok:
                    if ok:
                        ready(cfg, root, a, tag)
        return
    todo = [j for j in jobs if j.heat == (stage == "heat") and (not name or name == j.name)]
    if not todo:
        raise ValueError("No matching jobs")
    for j in todo:
        with claim(root / j.name) as ok:
            if not ok:
                continue
            if block_path(root, j, j.blocks).exists():
                info, _ = get(block_path(root, j, j.blocks), data=False)
                if info["plan"] != tag or info["job"] != asdict(j):
                    raise ValueError("Changed experiment")
                continue
            run_job(cfg, root, j, tag, limit=limit)
            if limit:
                return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "relax", "heat", "run"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--name", help="One assembly in relax, one trajectory otherwise")
    p.add_argument("--blocks", type=int, help="Stop after this many new blocks of one trajectory")
    args = p.parse_args()
    if args.blocks is not None and (args.blocks < 1 or args.stage not in {"heat", "run"}):
        p.error("Use positive --blocks on heat or run")
    operate(settings(), args.root, args.stage, name=args.name, limit=args.blocks)


if __name__ == "__main__":
    main()
