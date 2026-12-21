"""Reproduce the MD22 replay. Use the isolated Spark environment for --neural."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.cli import DATA, RAW
from atompile.fetch import atomic_json, client, digest
from nanollm.md22 import SHA, URL, evaluate, observables, reference, statistics, walls
from nanollm.neural import MODEL, REVISION, Ensemble


def validate(args):
    import torch

    xyz, z, energy, forces, summary = reference(args.original, args.raw)
    xyz, energy, forces = xyz[: args.limit], energy[: args.limit], forces[: args.limit]
    mask = walls(xyz[0])
    ref = observables(xyz, z, mask, forces)
    model = Ensemble(device=args.device, members=args.members)
    start = time.monotonic()
    # Assert independent molecules in a batch and compare against a rigid translation.
    a = next(model.batches(xyz[:1], z, 1))[1]
    b = next(model.batches(np.stack([xyz[0], xyz[0] + [1.0, -2.0, 0.5]]), z, 2))[1]
    check = float(np.max(abs(a - b)))
    if check > 0.01:
        raise ValueError(f"Batch or translation changed forces by {check:g} eV/A")
    print("Maximum batch / translation difference", check, flush=True)
    pred = np.empty_like(forces)
    energies = []
    traces = {key: [] for key in ref}
    n = 0
    for i, (e, f) in enumerate(model.batches(xyz, z, args.batch)):
        frames = f.shape[1]
        obs = [observables(xyz[n : n + frames], z, mask, one) for one in f]
        for key in ref:
            traces[key].append(np.stack([v[key] for v in obs]))
        energies.append(e)
        pred[n : n + frames] = f.mean(axis=0)
        n += frames
        if i % 16 == 0 or n == len(xyz):
            print(n, len(xyz), round(time.monotonic() - start, 2), "s", flush=True)
    if n != len(xyz):
        raise ValueError("Missing predictions")
    energies = np.concatenate(energies, axis=1)
    values = {k: np.concatenate(v, axis=1) for k, v in traces.items()}
    pe = energies.mean(axis=0)
    metrics = {k: statistics(ref[k], v.mean(axis=0)) for k, v in values.items()}
    metrics["site_force_ev_a"] = statistics(forces, pred)
    metrics["centered_energy_ev"] = statistics(energy - energy.mean(), pe - pe.mean())
    summary.update(
        model=MODEL,
        revision=REVISION,
        members=args.members,
        frames=n,
        metrics=metrics,
        device=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        torch=torch.__version__,
        max_translation_batch_difference_ev_a=check,
        member_torque_rmse=[
            statistics(ref["axial_torque_pn_nm"], v)["rmse"] for v in values["axial_torque_pn_nm"]
        ],
    )
    cols = {
        "frame": np.arange(n).tolist(),
        "energy_ev": energies.T.tolist(),
        **{k: v.swapaxes(0, 1).tolist() for k, v in values.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), args.out, compression="zstd")
    atomic_json(args.report, summary)
    print(metrics)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neural", action="store_true")
    p.add_argument("--original", type=Path, default=Path(".local/sources/md22.npz"))
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--out", type=Path)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.limit is not None and not 2 <= a.limit <= 5032:
        p.error("Choose 2..5032 frames")
    name = "md22-aimnet" if a.neural else "md22"
    if a.limit or a.members != 4:
        name += "-sample"
    a.out = a.out or DATA / (name + ".parquet")
    a.report = a.report or Path("reports") / (name + ".json")
    if not a.original.exists():
        a.original.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.original.with_suffix(".partial")
        with client() as network, network.stream("GET", URL) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for data in r.iter_bytes(1024**2):
                if f.tell() + len(data) > 85745429:
                    raise ValueError("Wrong MD22 file size")
                f.write(data)
        if digest(tmp) != SHA:
            raise ValueError("MD22 hash changed")
        tmp.replace(a.original)
    if a.neural:
        validate(a)
    else:
        evaluate(a.original, a.raw, a.out, a.report, a.limit)


if __name__ == "__main__":
    main()
