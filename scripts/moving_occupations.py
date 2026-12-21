"""Repeat all eight PBE midpoint checks, preserving each electronic treatment separately."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cluster_retry as strict
import moving_measure as measure
import numpy as np
import thermal_density as thermal

from atompile.fetch import digest

CFG = Path("configs/moving-occupations.json")
ROOT = Path("runs/moving-occupations")
MODES = ("integer", "fermi")


def read(path):
    return json.loads(path.read_bytes())


def specs(inputs, mode):
    c = read(CFG)
    data, x, jobs = measure.inputs(inputs, c["parent"])
    opt = data["config"]
    order = c["order"]
    if (
        mode not in MODES
        or c["integer"] != strict.PROTOCOL
        or c["probe_angstrom"] != thermal.STEP
        or c["move_angstrom"] != opt["move_angstrom"]
        or (c["method"], c["basis"], c["grid"])
        != (opt["pbe"]["reference"], opt["pbe"]["basis"], opt["pbe"]["grid"])
        or c["charge"]
        or c["spin"]
        or c["split"] != "diagnostic"
        or len(order) != len(set(order))
        or set(order) != {k for k, v in jobs.items() if v["pbe"]}
    ):
        raise ValueError("Changed geometry or electronic controls")
    tasks = []
    for j in order:
        item = jobs[j]
        topology = data["reference"][item["contact"]]
        z = np.asarray(topology["numbers"], np.int32)
        h, _, b = topology["center"]
        if (
            len(z) != 57
            or z.sum() % 2
            or not np.isin(z, [1, 6]).all()
            or z[h] != 1
            or z[b] != 6
            or not item["midpoint"]
        ):
            raise ValueError("Invalid contact")
        for tag, delta in shifts(c, mode).items():
            y, u = measure.probe(x[j], topology, delta)
            if (
                np.linalg.norm(np.delete(y - y[h], h, axis=0), axis=1).min()
                < opt["clearance_angstrom"]
            ):
                raise ValueError("Bad displacement")
            key = dict(
                geometry=j,
                fragment=item["sha256"],
                contact=item["contact"],
                choice=tag,
                shift_angstrom=delta,
                gradient=mode == "integer" or tag == "stay",
            )
            tasks.append((key, z, y, u, h))
    return c, opt, tasks


def shifts(c, mode):
    d, h = c["move_angstrom"], c["probe_angstrom"]
    if mode == "integer":
        return dict(toward=-d, stay=0.0, away=d)
    if mode != "fermi":
        raise ValueError("Unknown electronic treatment")
    return dict(stay=0.0, check_toward=-h, check_away=h, toward=-d, away=d)


def plan(c, mode, settings):
    files = [
        Path(__file__),
        *(Path(k.__file__) for k in (strict, measure, thermal, thermal.original, measure.qm)),
    ]
    return dict(
        config=digest(CFG),
        source=c["parent"],
        mode=mode,
        scripts={p.name: digest(p) for p in files},
        settings=settings,
        protocol=c[mode],
    )


def evaluate(c, mode, settings, task, dm, base):
    key, z, y, u, h = task
    initial = dm if key["choice"] != "stay" else None
    actual = None
    try:
        if mode == "integer":
            row, f = strict.strict(z, y, settings)
            if row["gap_ev"] <= 0:
                raise ValueError(f"Nonpositive unshifted gap {row['gap_ev']}")
            row["forces_ev_a"] = f.tolist()
        else:
            protocol = dict(**c[mode], settings=settings)
            row, actual = thermal.calculate(
                z, y, protocol, key["gradient"], initial, base.with_suffix(".latest.npy")
            )
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        return dict(status="failed", reason=str(exc)[:1024], exception=type(exc).__name__)
    if key["gradient"]:
        f = np.asarray(row["forces_ev_a"])
        if f.shape != (57, 3) or not np.isfinite(f).all():
            raise ValueError("Invalid force array")
        row.update(projected_ev_a=float(f[h] @ u))
    if actual is not None and key["choice"] == "stay":
        path = base.with_suffix(".npy")
        np.save(path, actual, allow_pickle=False)
        row.update(density=digest(path))
    return dict(status="computed", **row)


def recover(path, meta):
    if path.is_symlink():
        raise ValueError("Unexpected measurement link")
    r = read(path)
    if r["key"] != meta or measure.token(r["point"]) != r["sha256"]:
        raise ValueError("Mismatched calculation")
    return r["point"]


def run(args):
    mode = args.mode
    c, opt, tasks = specs(args.inputs, mode)
    settings = measure.settings("pbe", opt)
    meta = plan(c, mode, settings)
    sha = measure.token(meta)
    print(mode, sha, len(tasks), "positions", flush=True)
    if args.plan:
        return
    root = args.out / mode
    measure.protect(root / "plan.json", meta)
    failed = []
    dm = None
    for i, task in enumerate(tasks):
        key = task[0]
        j, tag = key["geometry"], key["choice"]
        if tag == "stay":
            dm = None
        identity = dict(plan=sha, **key)
        path = root / f"{j}-{tag}.json"
        print("Begin", mode, i + 1, "of", len(tasks), j, tag, flush=True)
        if not path.exists():
            if args.verify:
                raise FileNotFoundError(path)
            point = evaluate(c, mode, settings, task, dm, path)
            measure.protect(path, dict(key=identity, point=point, sha256=measure.token(point)))
        saved = recover(path, identity)
        if saved["status"] == "failed":
            failed.append([j, tag])
            print("Failed", j, tag, saved, flush=True)
            continue
        if mode == "fermi" and tag == "stay":
            density = path.with_suffix(".npy")
            if density.is_symlink() or digest(density) != saved["density"]:
                raise ValueError("Different initial density")
            dm = np.load(density, allow_pickle=False)
        print(mode, j, tag, saved["energy_ev"], saved["gap_ev"], flush=True)
    print("Attempts", len(tasks), "failed", failed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--inputs", type=Path, default=measure.INPUTS)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.inputs.resolve()):
        p.error("Keep results separate from coordinates")
    run(a)
