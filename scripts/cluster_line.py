"""Displace one contact H along its starting direction away from the bushing."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(xyz, target, n, unit, eval_force):
    # Resolve the narrow interval near 1.30 Å as well as the broader force response.
    offsets = sorted(
        {i * 0.01 for i in range(-18, 19)}
        | {
            sign * d
            for d in (1e-5, 5.0e-5, 0.0001, 0.0005, 0.001, 0.002, 0.005)
            for sign in (1, -1)
        }
    )
    table = []
    for shift in offsets:
        x = xyz.copy()
        x[target] += shift * unit
        dist = np.linalg.norm(x - x[target], axis=1)
        if np.min(np.delete(dist, target)) < 0.8:
            raise ValueError("Excessive H displacement")
        e, f = eval_force(x)
        if not np.isfinite(e) or not np.isfinite(f).all() or f.shape != x.shape:
            raise ValueError("Invalid force scan")
        table.append(
            dict(
                offset_angstrom=shift,
                energy_ev=float(e),
                force_ev_a=float(f[target] @ unit),
                gap_angstrom=float(dist[n]),
            )
        )
    return table


def xtb(xyz, t, z, unit):
    from types import SimpleNamespace

    import cluster_energy as qm

    cfg = qm.config(SimpleNamespace(method="xtb"))

    def compute(x):
        out, force = qm.single_xtb(z, x, cfg, True)
        return out["energy_ev"], force

    h, _, n = t["center"]
    return cfg, scan(xyz, h, n, unit, compute)


def airebo(xyz, t, z, unit):
    from nanollm.gears import stationary
    from nanollm.geometry import Atoms
    from nanollm.lammps import POTENTIAL_SHA256, Simulator

    k = len(t["source"])
    parts = (Atoms(z[:k], xyz[:k]), Atoms(z[k:], xyz[k:]))
    h, _, n = t["center"]
    cfg = dict(method="airebo", potential=POTENTIAL_SHA256, library=digest(stationary.SHARED))
    with stationary.forces(Simulator.local(), parts) as engine:
        return cfg, scan(xyz, h, n, unit, engine.compute)


def run(method, folder):
    files = folder / "inputs"
    manifest = json.loads((files / "index.json").read_bytes())
    out = folder / f"line-{method}"
    out.mkdir(exist_ok=True, parents=True)
    engine = xtb if method == "xtb" else airebo
    for key, sha in sorted(manifest["files"].items()):
        start = time.monotonic()
        src = files / (key + ".json")
        if digest(src) != sha:
            raise ValueError("Unverified cluster")
        data = json.loads(src.read_bytes())
        t = data["topology"]
        h, _, n = t["center"]
        xyz = np.asarray(data["coordinates_angstrom"])
        z = np.array(t["numbers"], dtype=np.int32)
        d = xyz[h] - xyz[n]
        unit = d / np.linalg.norm(d)
        file = out / (key + ".json")
        spec = dict(key=key, code=digest(Path(__file__)), input=sha)
        if method == "xtb":
            spec["companion"] = digest(Path(__file__).with_name("cluster_energy.py"))
        if file.exists():
            if json.loads(file.read_bytes())["recipe"] != spec:
                raise ValueError("Changed calculation")
            continue
        cfg, series = engine(xyz, t, z, unit)
        report = dict(recipe=spec, settings=cfg, unit=unit.tolist(), data=series)
        tmp = file.with_suffix(".partial")
        tmp.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        tmp.replace(file)
        best = min(series, key=lambda p: p["energy_ev"])
        print(
            key,
            len(series),
            "minimum at",
            best["offset_angstrom"],
            "elapsed",
            round(time.monotonic() - start, 2),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("xtb", "airebo"))
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    args = p.parse_args()
    run(args.method, args.root)
