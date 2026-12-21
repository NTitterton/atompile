"""Verify all pair bins on the first frame of every parent table with ASE."""

import argparse
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import separations as s
from ase import Atoms
from ase.neighborlist import neighbor_list

from atompile.atlas import referenced
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot

CUTS = np.array([0.25, 1.0, 2.25, 4.0, 6.25, 9.0, 16.0])


def independent(data):
    sizes, z, xyz, pbc, cells = data
    if len(sizes) != 1:
        raise ValueError("Check one frame at a time")
    a = Atoms(numbers=z, positions=xyz, cell=cells[0], pbc=pbc[0])
    types = Counter(map(int, z))
    values = {
        pair: np.inf
        for pair in combinations_with_replacement(sorted(types), 2)
        if pair[0] != pair[1] or types[pair[0]] > 1 or pbc.any()
    }
    i, j, images = neighbor_list("ijS", a, 4.00001, self_interaction=False)
    delta = a.positions[j] - a.positions[i]
    for k in range(3):
        delta += images[:, k : k + 1] * a.cell[k]
    d2 = sum(delta[:, k] ** 2 for k in range(3))
    for u, v, d in zip(z[i], z[j], d2, strict=True):
        key = min(u, v), max(u, v)
        values[key] = min(values[key], d)
    return {key: int(np.searchsorted(CUTS, d)) for key, d in values.items()}


def inspect(snapshot):
    counts = Counter()
    sources = Counter()
    frame = s.blank()
    with s.kernel() as fn:
        for path, row in sorted(snapshot.files.items()):
            if row.get("config") != "frames":
                continue
            file = referenced(snapshot.root, snapshot.files, path)
            with pq.ParquetFile(file) as f:
                cols = ["source", "atomic_numbers", "positions_angstrom", "cell_angstrom", "pbc"]
                b = next(f.iter_batches(columns=cols, batch_size=1, use_threads=False))
            data = s.arrays(b)
            frame.fill(0)
            s.measure(fn, frame, data, np.ones((1, 3), dtype=np.uint8))
            expected = independent(data)
            ix, jx, t = np.nonzero(frame[:, :, 0])
            found = {(int(i), int(j)): int(k) for i, j, k in zip(ix, jx, t, strict=True)}
            if found != expected or len(found) != int(frame[:, :, 0].sum()):
                raise ValueError(f"Different pair bins for {path}")
            sources[b["source"][0].as_py()] += 1
            counts.update(
                frames=1,
                sites=len(data[1]),
                periodic=int(data[3].any()),
                comparisons=len(found),
                within=sum(k < 7 for k in found.values()),
            )
            if counts["frames"] % 500 == 0:
                print(dict(counts), flush=True)
    return dict(
        spec=s.pin(snapshot),
        sample="first row of each physical frame table",
        sources=dict(sources),
        counts=dict(counts),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=Path("reports/separation-checks.json"))
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.snapshot.resolve()):
        p.error("Keep output separate")
    pa.set_cpu_count(1)
    result = inspect(Snapshot(args.snapshot, sha256=args.sha256))
    atomic_json(args.out, result)
    print(len(result["sources"]), result["counts"])
