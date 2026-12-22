"""Reconstruct the flexible control states, torques and complete energy accounting."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import bevel_launch as experiment
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import lammps
from nanollm.bevel import elastic
from nanollm.bevel import launch_checks as checks
from nanollm.bevel import launch_metrics as metrics

ARCHIVE = Path("reports/bevel-launch-runs.json.gz")
REPLAY = Path("reports/bevel-launch-replay.json")


def close(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(close(i, j) for i, j in zip(a, b, strict=True))
        )
    if isinstance(a, float):
        return isinstance(b, float) and bool(np.isclose(a, b, atol=2e-8, rtol=2e-10))
    return type(a) is type(b) and a == b


class Forces:
    def __init__(self):
        self.sim = lammps.Simulator.local()
        self.version = experiment.read(experiment.FLEX)["version_lammps"]
        self.rows = []

    def __call__(self, label, x, e, f):
        measured, vector = elastic.reload(self.sim, x, self.version)
        self.rows.append((label, float(abs(measured - e)), float(np.max(np.abs(vector - f)))))
        if max(self.rows[-1][1:]) > 2e-6:
            raise ValueError(f"Force or energy changed at {label}")

    def summary(self):
        e = max(self.rows, key=lambda r: r[1])
        f = max(self.rows, key=lambda r: r[2])
        return dict(
            build=experiment.host(),
            states=len(self.rows),
            digest=experiment.fingerprint(self.rows),
            energy_ev=e[1],
            energy_frame=e[0],
            force_ev_a=f[2],
            force_frame=f[0],
        )


def seed(cfg, a, tag, info, key, arrays, forces):
    if info["plan"] != tag or info["assembly"] != a:
        raise ValueError("Unexpected minimization")
    p = next(p for p in cfg["programs"] if p["assembly"] == a)
    design, _ = experiment.parts(cfg, p["id"])
    if info["design"] != asdict(design):
        raise ValueError("Unexpected mounting")
    if arrays.keys() != {"start", "relaxed", "history", "force", "final_force"}:
        raise ValueError("Missing relaxation data")
    x, y = arrays["start"], arrays["relaxed"]
    f, g, h = arrays["force"], arrays["final_force"], arrays["history"]
    fixed = elastic.restraints("anchors")
    checks.same(x, design.positions(), 2e-9, "initial position")
    if not np.array_equal(x[fixed], y[fixed]):
        raise ValueError("End translation during minimization")
    m = info["minimization"]
    solver = m["solver"]
    if (
        not solver["converged"]
        or not 0 < solver["iterations"] <= 1200
        or h.shape != (solver["evaluations"], 2)
        or not 0 <= solver["residual_fnorm_ev_a"] <= 0.005
        or max(m["repeat"].values()) > 2e-6
    ):
        raise ValueError("Invalid relaxation record")
    checks.same(
        solver["residual_fnorm_ev_a"], np.linalg.norm(g[~fixed]), 2e-8, "stationary force norm"
    )
    checks.same(h[:, 0].min(), m["final_ev"], 2e-6, "relaxation energy")
    for label, z, v, e in (("initial", x, f, m["energy_ev"]), ("settled", y, g, m["final_ev"])):
        contacts = elastic.inspect(z, 0.62)
        if contacts["excluded"] or not close(contacts, info[label]):
            raise ValueError("Invalid contacts before motion")
        r = elastic.reaction(z, v, design, contacts)
        if r["imbalance_nn"] > 1e-6 or max(r["lj_error_nn"].values()) > 1e-5:
            raise ValueError("Unbalanced starting forces")
        if forces is not None:
            forces(f"{a}-{label}", z, e, v)
    return dict(proof=key, info=info, arrays=checks.hash_arrays(x, f, y, g, h))


def trajectory(cfg, job, system, expected, previous, build, tag, blocks, forces):
    des, _ = experiment.parts(
        cfg, next(p["id"] for p in cfg["programs"] if p["assembly"] == job.assembly)
    )
    frames = []
    rows = []
    startkey = previous
    for k, (info, key, arrays) in enumerate(blocks):
        header = dict(plan=tag, job=asdict(job), build=build, block=k, previous=previous)
        if info != {**header, "state": info["state"], "reload_error": info["reload_error"]}:
            raise ValueError("Discontinuous or misidentified trajectory")
        state = experiment.unpack(info, arrays)
        trace = arrays["trace"]
        if (
            state.step != k * job.count
            or len(trace) != (job.count if k else 1)
            or not np.isclose(state.initial, expected.initial, atol=2e-9, rtol=0)
        ):
            raise ValueError("Inconsistent steps or energy reference")
        if k == 0:
            checks.check_start(system, state, expected)
            if info["reload_error"] is not None:
                raise ValueError("Unexpected initial reload")
        else:
            err = info["reload_error"]
            if len(err) != 2 or not all(0 <= x <= 2e-6 for x in err):
                raise ValueError("Invalid force comparison")
        stats = checks.check_state(system, state, trace, design=des)
        if forces is not None:
            forces(f"{job.name}-{k:03d}", state.x, state.potential, state.f)
        frames.append(dict(block=k, proof=key, again=info["reload_error"], **stats))
        rows.append(trace)
        previous = key
    if len(frames) != job.blocks + 1:
        raise ValueError("Incomplete trajectory")
    z = np.concatenate(rows)
    checks.check_trace(system, z, job.heat)
    if job.heat:
        outcome = dict(
            temperature_k=metrics.temperature(system, state.v),
            bath_ev=state.bath,
            absolute_residual_ev=float(np.max(np.abs(z[:, 11]))),
        )
        readings = []
    else:
        outcome, readings = metrics.flexible(system, z)
    return dict(
        job=asdict(job),
        source=startkey,
        frames=frames,
        trace=checks.hash_arrays(z),
        steps=len(z) - 1,
        max_imbalance_nn=float(z[:, 16].max()),
        summary=outcome,
        readings=readings,
    )


def directory_blocks(root, job):
    for k in range(job.blocks + 1):
        yield experiment.get(experiment.block_path(root, job, k))


def collect(cfg, root, forces=None):
    spec = experiment.spec(cfg)
    tag = experiment.fingerprint(spec)
    runs = {}
    seeds = {}
    for a in cfg["assemblies"]:
        seeds[a] = seed(cfg, a, tag, *experiment.get(experiment.seed_path(root, a)), forces)
    for job in experiment.schedule(cfg):
        print(job.name, flush=True)
        system, initial, key, build = experiment.start(cfg, root, job, tag, native=False)
        runs[job.name] = trajectory(
            cfg, job, system, initial, key, build, tag, directory_blocks(root, job), forces
        )
    return document(cfg, spec, seeds, runs)


def document(cfg, spec, seeds, runs):
    if set(seeds) != set(cfg["assemblies"]) or list(runs) != [
        j.name for j in experiment.schedule(cfg)
    ]:
        raise ValueError("Missing or repeated trial")
    control = []
    for p in cfg["programs"]:
        drawing, drive = experiment.parts(cfg, p["id"])
        u = cfg["duty"]
        for load in u["load_pn_nm"]:
            q = experiment.d.Run(u["pitch_ps"], load)
            summary, samples = metrics.rigid(cfg, drawing, q, drive)
            control.append(dict(program=p["id"], load=load, summary=summary, readings=samples))
    return dict(plan=spec, tag=experiment.fingerprint(spec), starts=seeds, runs=runs, rigid=control)


def read(path=ARCHIVE):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    if obj["plan"] != experiment.spec(experiment.settings()) or obj[
        "tag"
    ] != experiment.fingerprint(obj["plan"]):
        raise ValueError("Unexpected motion plan")
    return obj


def check(result, path, verify):
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
        path.write_bytes(gzip.compress(raw, mtime=0))
    if not close(read(path), result):
        raise ValueError("Motion archive changed")
    print(path, digest(path), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=experiment.ROOT)
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--recompute", type=Path, help="Also check every state in LAMMPS and save the audit"
    )
    args = p.parse_args()
    cfg = experiment.settings()
    forces = Forces() if args.recompute else None
    result = collect(cfg, args.root, forces)
    check(result, args.archive, args.verify)
    if forces is not None:
        data = dict(
            archive=digest(args.archive), checker=digest(Path(__file__)), **forces.summary()
        )
        if args.recompute.exists() and data != experiment.read(args.recompute):
            raise ValueError("Use a new force report when changing systems")
        atomic_json(args.recompute, data)
        print(data["states"], data["force_ev_a"], data["energy_ev"])


if __name__ == "__main__":
    main()
