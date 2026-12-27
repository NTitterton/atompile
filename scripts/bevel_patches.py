"""Move one carbon or the entire output fragment on the excluded cold state."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

CONFIG = Path("configs/bevel-patches.json")
PIN = "345ba1ea69289ce12a2e5ef05d53e28399dd8d60fb211e587f9089fb44db5a66"
ROOT = Path("runs/bevel-patches")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different patch plan")
    return json.loads(CONFIG.read_bytes())


def records(spec):
    t = spec["topology"]
    x = np.asarray(spec["coordinates_angstrom"], dtype=float)
    z = np.asarray(t["numbers"], dtype=np.int32)
    axis = np.asarray(spec["axis"], dtype=float)
    ids = spec["move"]
    if (
        not np.isin(z, [1, 6]).all()
        or z.sum() % 2
        or not 0 < len(z) <= 500
        or x.shape != (len(z), 3)
        or not np.isfinite(x).all()
        or axis.shape != (3,)
        or not np.isclose(np.linalg.norm(axis), 1, rtol=0, atol=1e-10)
        or len(set(ids)) != len(ids)
        or not ids
        or min(ids) < 0
        or max(ids) >= len(z)
    ):
        raise ValueError("Invalid fragment")
    return z, x, axis, ids


def coordinates(x, axis, ids, delta):
    moved = x.copy()
    moved[ids] += delta * axis
    return moved


def recipe(args):
    model = args.method
    source = dict(protocol=PIN, driver=digest(Path(__file__)))
    if model in ("xtb", "pbe"):
        import cluster_energy as qm

        return dict(
            source,
            engine=digest(Path(qm.__file__)),
            settings=qm.config(args),
            hartree=qm.HARTREE,
            bohr=qm.BOHR,
        )
    if model == "airebo":
        from nanollm import lammps
        from nanollm.gears import stationary

        return dict(
            source,
            engine=digest(Path(stationary.__file__)),
            library=digest(stationary.SHARED),
            template=digest(Path(lammps.__file__)),
            potential=lammps.POTENTIAL_SHA256,
        )
    from nanollm.bevel import force_cpu

    return dict(source, model=model, engine=force_cpu.provenance())


def evaluate(model, params, z, x, gradient, neural):
    if model in ("xtb", "pbe"):
        import cluster_energy as qm

        calc = qm.single_xtb if model == "xtb" else qm.single_dft
        result, f = calc(z, x, params["settings"], gradient)
        e = result.pop("energy_ev")
        return [e], None if f is None else f[None], result
    if model == "airebo":
        from nanollm.gears import stationary
        from nanollm.geometry import Atoms
        from nanollm.lammps import Simulator

        # Both LAMMPS groups use the same AIREBO equation, including cross terms.
        pieces = (Atoms(z[:1], x[:1]), Atoms(z[1:], x[1:]))
        with stationary.forces(Simulator.local(), pieces) as batch:
            e, f = batch.compute(x)
        return [e], f[None], {}
    e, f, q = neural(x, z)
    return (
        e.tolist(),
        f,
        dict(
            max_charge_e=np.abs(q).max(axis=1).tolist(),
            net_charge_e=q.sum(1, dtype=np.float64).tolist(),
        ),
    )


def predict(args, cfg):
    base = args.root
    plan = json.loads((base / "inputs/index.json").read_bytes())
    if plan["protocol"] != PIN or plan["source"]["array_sha256"] != cfg["sha256"]:
        raise ValueError("Different cold control")
    method = args.method
    variant = method if method != "pbe" else f"pbe-{args.basis}-{args.grid}"
    folder = base / variant
    folder.mkdir(exist_ok=True, parents=True)
    params = recipe(args)
    py = None
    if method.startswith("aimnet"):
        from nanollm.bevel.force_cpu import Predictor

        py = Predictor()
        if method == "aimnet":
            for calculator in py.m.models:
                calculator.set_lrcoulomb_method("simple")
    for key, expected in plan["files"].items():
        if args.key and key not in args.key:
            continue
        if key not in {f"{s}-{i}" for s in ("core", "tooth") for i in cfg["shells"]}:
            raise ValueError("Unexpected geometry")
        path = base / "inputs" / (key + ".json")
        if digest(path) != expected:
            raise ValueError("Different fragment")
        spec = json.loads(path.read_bytes())
        if method == "pbe" and (
            spec["depth"] > 3 or (variant != "pbe-def2-svp-1" and spec["depth"] != 2)
        ):
            continue
        z, x, axis, ids = records(spec)
        h = cfg["spacing_angstrom"]
        for label, step in (("mid", 0.0), ("minus", -h), ("plus", h)):
            signature = dict(params, key=key, origin=expected, step=step)
            target = folder / f"{key}-{label}.json"
            if target.exists():
                if json.loads(target.read_bytes())["recipe"] != signature:
                    raise ValueError("Changed method or source")
                continue
            print(variant, key, label, len(x), flush=True)
            start = time.monotonic()
            e, f, stats = evaluate(
                method, params, z, coordinates(x, axis, ids, step), step == 0, py
            )
            if not np.isfinite(e).all():
                raise ValueError("Nonfinite energy")
            if not step:
                if f.shape != (len(e), len(z), 3) or not np.isfinite(f).all():
                    raise ValueError("Missing force")
                stats["force_ev_a"] = f.tolist()
            data = dict(
                recipe=signature, energy_ev=e, seconds=round(time.monotonic() - start, 3), **stats
            )
            tmp = target.with_suffix(".partial")
            tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
            tmp.replace(target)
            print("elapsed", data["seconds"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("prepare", "xtb", "pbe", "aimnet", "aimnet-dsf", "airebo"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument(
        "--key", nargs="+", choices=[f"{n}-{i}" for n in ("tooth", "core") for i in range(1, 7)]
    )
    p.add_argument("--basis", choices=("def2-svp", "def2-tzvp"), default="def2-svp")
    p.add_argument("--grid", type=int, choices=(1, 2), default=1)
    args = p.parse_args()
    cfg = settings()
    if args.method == "prepare":
        from nanollm.bevel import patches
        from nanollm.bevel.forcecheck import inputs

        patches.inputs(cfg, args.root / "inputs", inputs(), PIN)
        return
    if args.basis == "def2-tzvp" and args.grid != 1:
        p.error("Use the triple-zeta basis on the first grid")
    predict(args, cfg)


if __name__ == "__main__":
    main()
