"""Fixed-site PBE-D3(BJ) gradient checks along the two short H contact profiles."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cluster_energy as qm
import numpy as np


def compute(root, key, millis):
    parent = root / "pbe-def2-svp-1" / f"{key}.json"
    zero = json.loads(parent.read_bytes())
    geom = root / "inputs" / f"{key}.json"
    source = json.loads(geom.read_bytes())
    t = source["topology"]
    xyz = np.asarray(source["coordinates_angstrom"])
    z = np.asarray(t["numbers"], dtype=np.int32)
    h, _, near = t["center"]
    unit = xyz[h] - xyz[near]
    unit /= np.linalg.norm(unit)
    base = zero["recipe"]
    cfg = qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    if (
        key != f"{t['contact']}-{t['shell']}-{source['preparation']}"
        or t["shell"] not in (1, 2)
        or not np.isin(z, [1, 6]).all()
        or z.sum() % 2
        or base["key"] != key
        or base["offset_angstrom"] != 0
        or base["settings"] != cfg
        or base["script"] != qm.digest(Path(qm.__file__))
        or base["source"] != qm.digest(geom)
        or base["bohr_angstrom"] != qm.BOHR
        or base["hartree_ev"] != qm.HARTREE
        or abs(np.dot(zero["forces_ev_a"][h], unit) - zero["projected_h_ev_a"]) > 1e-9
    ):
        raise ValueError("Reference geometry, method or software changed")
    if abs(millis) not in (10, 50, 100, 150, 180):
        raise ValueError("Unsupported displacement")
    dest = root / "line-pbe-def2-svp-1" / key
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / f"{millis:+04d}.json"
    shift = round(millis / 1000, 3)
    recipe = dict(
        **{**base, "offset_angstrom": shift},
        center=qm.digest(parent),
        profile=qm.digest(Path(__file__)),
    )
    if file.exists():
        if json.loads(file.read_bytes())["recipe"] != recipe:
            raise ValueError("Existing displacement used a different protocol")
        return
    moved = xyz.copy()
    moved[h] += unit * shift
    distances = np.linalg.norm(moved - moved[h], axis=1)
    if np.min(np.delete(distances, h)) < 0.8 or not np.isfinite(moved).all():
        raise ValueError("Invalid displaced geometry")
    print("Starting", key, millis, flush=True)
    start = time.monotonic()
    stats, forces = qm.single_dft(z, moved, cfg, True)
    residue = float(np.linalg.norm(forces.sum(axis=0)))
    if not np.isfinite(forces).all() or residue > 0.005:
        raise ValueError("Unbalanced gradient")
    record = dict(
        recipe=recipe,
        seconds=round(time.monotonic() - start, 3),
        **stats,
        forces_ev_a=forces.tolist(),
        gap_angstrom=float(distances[near]),
        h_angstrom=moved[h].tolist(),
        projected_h_ev_a=float(forces[h] @ unit),
        net_force_ev_a=residue,
    )
    tmp = file.with_suffix(f".{os.getpid()}.partial")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    tmp.replace(file)
    print(
        key,
        millis,
        "energy change",
        round(stats["energy_ev"] - zero["energy_ev"], 6),
        "force",
        round(record["projected_h_ev_a"], 6),
        "elapsed",
        record["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shell", type=int, choices=[1, 2])
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        default=[10, -10, 100, -100, 150, -150, 50, -50, 180, -180],
        help="Signed thousandths of an angstrom",
    )
    args = p.parse_args()
    for offset in args.offsets:
        for state in ("damped", "opened"):
            for contact in ("h15558", "h15703"):
                compute(args.root, f"{contact}-{args.shell}-{state}", offset)
