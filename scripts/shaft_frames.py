"""Recover atomic motion for the first registered bearing seed without changing the dynamics."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm import dynamics, geometry, lammps, shaft_drift
from nanollm import spin_transfer as spin

ROOT = Path("runs/shaft-frames")
PARENT = Path("runs/shaft-drift")
EVERY = 400


def observe(b, cfg, seed):
    steps = cfg["steps"]
    text = dynamics.spin_script(b, cfg["temperature_k"], seed, cfg["warmup_steps"], steps)
    marker = f"\nrun {steps}\n"
    if text.count(marker) != 1 or steps % EVERY:
        raise ValueError("Expected one production run with complete intervals")
    extra = (
        f"\ndump atoms all custom {EVERY} frames.dump id type x y z vx vy vz fx fy fz\n"
        "dump_modify atoms sort id format float %.16g"
    )
    return text.replace(marker, extra + marker)


def run(plan, sim, arm, folder):
    cfg = plan["settings"]
    name = plan["requests"][0]["selected"][arm]["design"]
    seed = cfg["seeds"][0]
    parent = PARENT / "trajectories" / f"{name}-{seed}.json"
    src = spin.read(parent)
    b = geometry.Bearing.parse(name)
    script = observe(b, cfg, seed)
    if (
        src["binary"] != digest(sim.binary)
        or src["input_sha256"] != spin.script_id(b, cfg, seed)
        or src["plan"] != digest(PARENT / "plan.json")
        or plan != spin.read(PARENT / "plan.json")
    ):
        raise ValueError("Mismatched simulation inputs")
    target = folder / f"{arm}.dump"
    receipt = folder / f"{arm}.json"
    if receipt.exists() and target.exists():
        record = spin.read(receipt)
        if (
            record["dump"] != digest(target)
            or record["parent"] != digest(parent)
            or record["script"] != hashlib.sha256(script.encode()).hexdigest()
        ):
            raise ValueError("Different output or input")
        return record
    print("Recording", arm, name, seed, flush=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        root = Path(tmp)
        lammps.write_data(root, b.parts())
        output = sim.run(root, script)
        _, _, series = lammps.tables(output)
        final = np.loadtxt(root / "final.dump", skiprows=9)
        if len(final) != sum(len(a) for a in b.parts()):
            raise ValueError("Missing atoms")
        t = src["trace"]
        actual = dict(
            time_ps=series[:, 0] * dynamics.DT_PS,
            total_energy_ev=series[:, 1],
            shaft_center_angstrom=series[:, 2:5],
            lz_amu_a2_per_ps=series[:, 5],
            izz_amu_a2=series[:, 6],
            final_xyz_angstrom=final[:, 2:],
        )
        if not all(np.array_equal(x, t[k]) for k, x in actual.items()):
            raise ValueError("The atom recording changed dynamics")
        first = root / "frames.dump"
        first.replace(target)
        record = dict(
            arm=arm,
            bearing=name,
            seed=seed,
            steps=cfg["steps"],
            stride=EVERY,
            readings=len(series),
            atoms=len(final),
            parent=digest(parent),
            binary=src["binary"],
            script=hashlib.sha256(script.encode()).hexdigest(),
            dump=digest(target),
        )
        atomic_json(receipt, record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    a = p.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = shaft_drift.prepare()
    sim = spin.LongSpin.local()
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for item in pool.map(lambda group: run(plan, sim, group, ROOT), shaft_drift.ARMS):
            print(
                "Exactly reproduced",
                item["arm"],
                item["readings"],
                "thermodynamic samples",
                flush=True,
            )
