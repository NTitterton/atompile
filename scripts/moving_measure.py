"""Resume independent single points on mapped, static 57-atom snapshots of a moving support."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cluster_energy as qm
import numpy as np

CONFIG = Path("configs/moving-contacts.json")
INPUTS = Path("runs/moving-contacts/inputs")
METHODS = ("airebo", "xtb", "pbe")
STEPS = ("stay", "away", "toward")
SMALL = ("check_away", "check_toward")


def token(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, allow_nan=False).encode()).hexdigest()


def protect(path, obj):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
        tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    if path.is_symlink() or json.loads(path.read_bytes()) != obj:
        raise ValueError("Different record at " + str(path))


def inputs(folder, pin):
    path = folder / "inputs.json"
    if qm.digest(path) != pin:
        raise ValueError("Wrong input hash")
    d = json.loads(path.read_bytes())
    cfg = json.loads(CONFIG.read_bytes())
    if cfg != d["config"] or cfg["split"] != "diagnostic" or cfg["choices"] != list(STEPS):
        raise ValueError("Unexpected scope or controls")
    for f, h in d["files"].items():
        if f not in ("fragments.npy", "forces.npy") or qm.digest(folder / f) != h:
            raise ValueError("Different coordinate or force file")
    x = np.load(folder / "fragments.npy", allow_pickle=False)
    count = d["unique"]
    if x.shape != (count, cfg["atoms"], 3) or not np.isfinite(x).all() or x.dtype.str != "<f8":
        raise ValueError("Missing inputs")
    jobs = {}
    for r in d["records"]:
        if "excluded" in r:
            continue
        j = r["id"]
        m = d["frames"][r["frame"]]
        item = dict(id=j, contact=r["contact"], sha256=r["sha256"])
        if (
            not 0 <= j < count
            or m["split"] != cfg["split"]
            or hashlib.sha256(r["contact"].encode() + x[j].tobytes()).hexdigest() != r["sha256"]
        ):
            raise ValueError("Mismatched input")
        q = jobs.setdefault(j, dict(**item, midpoint=False, pbe=False))
        if any(q[k] != v for k, v in item.items()):
            raise ValueError("Duplicate with different geometry")
        for name in ("midpoint", "pbe"):
            q[name] |= m[name]
    if list(jobs) != list(range(count)) or sum(j["pbe"] for j in jobs.values()) != 8:
        raise ValueError("Missing checkpoints")
    return d, x, jobs


def settings(method, cfg):
    if method == "airebo":
        from nanollm import lammps
        from nanollm.gears import stationary

        sim = lammps.Simulator.local()
        return dict(
            model=cfg["classical_method"],
            potential=qm.digest(sim.potential),
            library=qm.digest(stationary.SHARED),
            implementation=qm.digest(Path(stationary.__file__)),
            interface=qm.digest(Path(lammps.__file__)),
        )
    if method not in METHODS:
        raise ValueError("Unknown method")
    opt = cfg["pbe"]
    q = qm.config(SimpleNamespace(method=method, grid=opt["grid"], basis=opt["basis"]))
    if q["model"] != (opt["reference"] if method == "pbe" else cfg["electronic_method"]):
        raise ValueError("Unrecognized electronic method")
    return q


def plan(method, cfg, pin):
    return dict(
        inputs=pin,
        method=method,
        solver=settings(method, cfg),
        script=qm.digest(Path(__file__)),
        engine=qm.digest(Path(qm.__file__)),
    )


def offsets(q, cfg, method):
    d = cfg["move_angstrom"]
    ans = dict(zip(STEPS, (0, d, -d), strict=True))
    if q["midpoint"] and method != "pbe":
        h = cfg["finite_difference"]["step_angstrom"]
        ans.update(zip(SMALL, (h, -h), strict=True))
    return ans


def probe(x, t, delta):
    h, _, b = t["center"]
    u = x[h] - x[b]
    u /= np.linalg.norm(u)
    y = x.copy()
    y[h] += u * delta
    return y, u


def evaluate(method, settings, z, y, native, gradient):
    if method == "airebo":
        from nanollm.gears import stationary
        from nanollm.geometry import Atoms
        from nanollm.lammps import Simulator

        parts = Atoms(z[:native], y[:native]), Atoms(z[native:], y[native:])
        with stationary.forces(Simulator.local(), parts) as eng:
            e, f = eng.compute(y)
        return dict(energy_ev=float(e)), f if gradient else None
    if method == "xtb":
        return qm.single_xtb(z, y, settings, gradient)
    if method == "pbe":
        return qm.single_dft(z, y, settings, gradient)
    raise ValueError("Unexpected method")


def result(method, recipe, t, x, delta, cfg, gradient):
    y, u = probe(x, t, delta)
    z = np.asarray(t["numbers"], np.int32)
    i = t["center"][0]
    if (
        np.linalg.norm(np.delete(y - y[i], i, axis=0), axis=1).min() < cfg["clearance_angstrom"]
        or z[i] != 1
        or z.sum() % 2
    ):
        raise ValueError("Unverified displacement or fragment")
    try:
        stats, f = evaluate(method, recipe["solver"], z, y, cfg["native"], gradient)
    except (RuntimeError, ValueError) as exc:
        return dict(status="failed", exception=type(exc).__name__, reason=str(exc)[:512])
    if not np.isfinite(stats["energy_ev"]) or (f is not None) != gradient:
        raise ValueError("Missing energy or force")
    if gradient:
        if f.shape != x.shape or not np.isfinite(f).all():
            raise ValueError("Invalid gradient")
        stats.update(force_ev_a=f.tolist(), projected_ev_a=float(f[i] @ u))
    return dict(status="computed", **stats)


def point_key(recipe_id, q, key, delta, gradient):
    return dict(recipe=recipe_id, job=q, choice=key, shift_angstrom=delta, gradient=gradient)


def read(path, expected):
    if path.is_symlink():
        raise ValueError("Unexpected link")
    saved = json.loads(path.read_bytes())
    if saved["key"] != expected or token(saved["result"]) != saved["sha256"]:
        raise ValueError("Unexpected point at " + str(path))
    return saved["result"]


def run(a):
    method = a.method
    data, x, jobs = inputs(a.inputs, a.sha256)
    cfg = data["config"]
    recipe = plan(method, cfg, a.sha256)
    pid = token(recipe)
    out = a.output / method / pid
    protect(out / "plan.json", recipe)
    selected = [q for q in jobs.values() if method != "pbe" or q["pbe"]]
    batch = selected[a.rank :: a.parts]
    count = failed = 0
    start = time.monotonic()
    print("Plan", pid, len(selected), "geometries", len(batch), "in this partition", flush=True)
    for n, q in enumerate(batch, 1):
        if a.limit and n > a.limit:
            break
        j = q["id"]
        t = data["reference"][q["contact"]]
        for key, delta in offsets(q, cfg, method).items():
            path = out / f"{j // 100:03}" / f"{j:05}-{key}.json"
            gradient = key == "stay" if method == "pbe" else key in STEPS
            expected = point_key(pid, q, key, delta, gradient)
            if not path.exists():
                if a.verify:
                    raise ValueError("Missing point " + str(path))
                if method == "pbe":
                    print("Begin", j, key, flush=True)
                r = result(method, recipe, t, x[j], delta, cfg, gradient)
                protect(path, dict(key=expected, result=r, sha256=token(r)))
            r = read(path, expected)
            count += 1
            if r["status"] != "computed":
                failed += 1
                if failed < 5:
                    print("Failed", j, key, r, flush=True)
            if method == "pbe" or n == 1:
                print(j, key, r["status"], r.get("energy_ev"), flush=True)
        if n % 100 == 0 or n == len(batch) or n == a.limit:
            print(
                method,
                n,
                "of",
                len(batch),
                count,
                "points",
                failed,
                "failed",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    if failed == count:
        raise ValueError("No usable results")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("--sha256", required=True)
    p.add_argument("--inputs", type=Path, default=INPUTS)
    p.add_argument("--output", type=Path, default=Path("runs/moving-contacts/measurements"))
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (
        a.output.resolve().is_relative_to(a.inputs.resolve())
        or not 0 <= a.rank < a.parts
        or a.limit is not None
        and a.limit <= 0
    ):
        p.error("Keep outputs separate and supply valid partitions and limit")
    run(a)
