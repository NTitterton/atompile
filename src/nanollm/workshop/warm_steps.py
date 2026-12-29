"""Resumable preparations and load triplets. Every branch gets a new force engine."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from atompile.fetch import digest
from nanollm.lammps import Simulator

from . import warm_rim as m
from . import warm_starts as p


def require_space(path, gb, size):
    if not math.isfinite(gb) or gb < 1 or shutil.disk_usage(path).free < 1e9 * gb + size:
        raise ValueError("Keep reserve free")


def exact(path, data):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
    if path.stat().st_size != len(data) or path.read_bytes() != data:
        raise ValueError("Different saved file")


def encode(report):
    return (
        json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def validated(plan, seal, lib=None):
    if digest(plan) != seal:
        raise ValueError("Check the measured inventory digest")
    data = json.loads(plan.read_bytes())
    cfg = p.settings()
    if (
        data["config"] != p.PIN
        or data["cases"] != p.jobs(cfg)
        or data["engine"] != p.VERSION
        or data["potential"] != p.POTENTIAL_SHA256
        or (lib is not None and (digest(lib) != data["library"] or data["numpy"] != np.__version__))
        or not all(digest(Path(f)) == h for f, h in data["sources"].items())
    ):
        raise ValueError("Different implementation or job grid")
    return cfg, data


def startup(cfg, job, b):
    v = np.zeros_like(b.q0)
    bath = None
    if job["seed"]:
        bath = m.Heat(
            b,
            job["seed"],
            job["stream"],
            cfg["kelvin"],
            cfg["friction_per_ps"],
            job["step_fs"] * 0.001,
            coarse=job["step_fs"] == cfg["step_fs"],
        )
        v = bath.initial.copy()
    return b.q0.copy(), v, bath


def integrate(motion, steps, every):
    if motion.steps or steps <= 0 or every <= 0 or steps % every:
        raise ValueError("Incomplete or mismatched integration plan")
    samples = [motion.sample()]
    stop = None
    for j in range(steps):
        try:
            motion.advance()
            if (j + 1) % every == 0:
                samples.append(motion.sample())
        except m.Instability as e:
            stop = dict(step=j + 1, reason=str(e))
            break
    return samples, stop


def phase(gear, engine, job, cfg, q, v, name, load, bath):
    dt = job["step_fs"]
    warm = name == "heat"
    if (bath is not None) != warm or (warm and (not job["seed"] or load != 0)):
        raise ValueError("Incorrect branch")
    duration = cfg["heating_fs" if warm else "hold_fs"]
    steps = m.count(duration, dt)
    every = m.count(cfg["sample_fs"], dt)
    b = gear.fixture
    run = m.Motion(b, engine.compute, q, v, dt, load, bath=bath)
    initial = run.state
    if np.array_equal(q, b.q0) and (
        abs(initial.u - gear.meta["potential_eV"]) > 2e-6
        or np.max(np.abs(initial.f - gear.zero[:, 3:])) > 2e-6
    ):
        raise ValueError("Different static start")
    samples, stop = integrate(run, steps, every)
    end = run.state
    packed = b"" if stop else end.packed(b)
    info = dict(
        case=job["id"],
        branch=name,
        load_pN_nm=load,
        steps=steps,
        start=initial.key,
        initial_state=hashlib.sha256(initial.packed(b)).hexdigest(),
        end=None if stop else end.key,
        endpoint=None if stop else hashlib.sha256(packed).hexdigest(),
        stop=stop,
        samples=samples,
    )
    return info, packed


def endpoint(row, b, packed):
    if (
        row["stop"] is not None
        or len(packed) != len(b.x0) * 72
        or hashlib.sha256(packed).hexdigest() != row["endpoint"]
    ):
        raise ValueError("Missing or different endpoint")
    data = np.frombuffer(packed, dtype="<f8").reshape(-1, 9)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite endpoint")
    x, cart, f = np.split(data, 3, axis=1)
    last = row["samples"][-1]
    q = np.r_[x[b.free].ravel(), last[0]]
    v = np.r_[cart[b.free].ravel(), last[1]]
    if (
        m.checksum(q, v) != row["end"]
        or not np.array_equal(x, b.place(q))
        or not np.array_equal(cart, b.velocity(x, v))
        or not math.isclose(last[3], b.kinetic(v), rel_tol=1e-13, abs_tol=1e-11)
        or not math.isclose(last[4], b.project(x, f)[-1], rel_tol=1e-13, abs_tol=1e-9)
        or not math.isclose(
            last[9], float(np.max(np.linalg.norm(x - b.x0, axis=1))), rel_tol=1e-13, abs_tol=1e-11
        )
    ):
        raise ValueError("Invalid phase point")
    return q, v, f


def reread(path, state):
    if path.is_symlink() or state.is_symlink() or path.stat().st_size > 200000:
        raise ValueError("Unexpected path")
    blob = path.read_bytes()
    text, tag = blob.rstrip(b"\n").rsplit(b"\n", 1)
    if hashlib.sha256(text).hexdigest().encode() != tag:
        raise ValueError("Changed integration record")
    row = json.loads(text)
    if encode(row).strip() != text:
        raise ValueError("Unexpected encoding")
    if row["stop"]:
        if state.exists() or row["endpoint"] or row["end"]:
            raise ValueError("Unexpected state following failure")
        return row, b""
    if state.stat().st_size > 900000:
        raise ValueError("Unexpected state size")
    raw = state.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["endpoint"]:
        raise ValueError("Different state")
    return row, raw


def write_point(path, state, row, raw):
    if raw:
        exact(state, raw)
    text = encode(row)
    h = hashlib.sha256(text.strip()).hexdigest()
    exact(path, text + h.encode() + b"\n")


def phases(cfg, job):
    labels = dict(zip(["zero", "positive", "negative"], cfg["loads_pN_nm"], strict=True))
    return ({"heat": 0} if job["seed"] else {}) | labels


def locations(root, stage, job, name):
    base = root / stage / job["id"]
    return base / (name + ".txt"), base / (name + ".bin")


def worker(spec):
    root, starts, library, plan, seal, i, stage, reserve = spec
    if stage not in ("measure", "repeat"):
        raise ValueError("Bad stage")
    cfg, inventory = validated(plan, seal, library)
    job = inventory["cases"][i]
    gear = p.recover(cfg, job["stream"], starts)
    info = inventory["fixtures"][job["stream"]]
    if any(info[k] != v for k, v in gear.meta.items()):
        raise ValueError("Drawing changed")
    b = gear.fixture
    sim = Simulator.local()
    q, v, bath = startup(cfg, job, b)
    jobs = phases(cfg, job)
    names = list(jobs)
    if stage == "repeat":
        names = (["heat"] if bath else []) + ["negative", "positive", "zero"]
    count = 0
    warmed = None
    for name in names:
        path, state = locations(root, stage, job, name)
        if path.parent.is_symlink() or path.parent.parent.is_symlink():
            raise ValueError("Unexpected directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.resolve() != path.parent:
            raise ValueError("Path mismatch")
        if stage == "repeat":
            earlier = reread(*locations(root, "measure", job, name))
        if not path.exists():
            require_space(root, reserve, 5_000_000)
            with gear.engine(sim, library) as engine:
                if engine.version != p.VERSION:
                    raise ValueError("LAMMPS version mismatch")
                row, raw = phase(
                    gear, engine, job, cfg, q, v, name, jobs[name], bath if name == "heat" else None
                )
            require_space(root, reserve, 2_000_000)
            write_point(path, state, row, raw)
        row, raw = reread(path, state)
        if (
            row["case"] != job["id"]
            or row["branch"] != name
            or row["load_pN_nm"] != jobs[name]
            or row["start"] != m.checksum(q, v)
        ):
            raise ValueError("Changed start")
        if stage == "repeat" and (row, raw) != earlier:
            raise ValueError("Independent integration disagrees")
        count += row["steps"] if row["stop"] is None else row["stop"]["step"] - 1
        print(stage, job["id"], name, "done", count, flush=True)
        if warmed and abs(row["samples"][0][2] - warmed["samples"][-1][2]) > 2e-6:
            raise ValueError("Energy changed on restarting")
        if row["stop"]:
            if name == "heat":
                break
            continue
        new_q, new_v, _ = endpoint(row, b, raw)
        if name == "heat":
            warmed = row
            q, v = new_q, new_v
    return job["id"], count
