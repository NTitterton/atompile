"""Locate frames with a pair at or below 0.5 angstrom and independently enumerate it."""

from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import separations as s
from ase import Atoms
from ase.neighborlist import neighbor_list

from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from atompile.stream import frame_batches

SOURCE = Path(__file__).resolve()
C_FILE = SOURCE.with_suffix(".c")


@contextmanager
def kernel():
    with tempfile.TemporaryDirectory(prefix="atompile-close-") as build:
        path = Path(build) / "close.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-ffp-contract=off",
                "-shared",
                str(C_FILE),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(path)).close_pairs
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int, ctypes.c_int] + [
            np.ctypeslib.ndpointer(dtype=t, ndim=n, flags="C_CONTIGUOUS")
            for t, n in (
                (np.int32, 1),
                (np.float64, 2),
                (np.uint8, 2),
                (np.float64, 3),
                (np.uint8, 1),
            )
        ]
        yield fn


def screen(fn, data):
    n, _, xyz, pbc, cell = data
    if (
        n.ndim != 1
        or n.dtype.kind not in "iu"
        or not 1 <= len(n) <= 32768
        or n.min() < 1
        or n.sum() != len(xyz)
        or not len(xyz) < 2**31
        or xyz.shape != (len(xyz), 3)
        or cell.shape != (len(n), 3, 3)
        or pbc.shape != (len(n), 3)
        or not np.array_equal(pbc, pbc.astype(bool))
        or not np.isfinite(xyz).all()
        or not np.isfinite(cell).all()
    ):
        raise ValueError("Invalid screening inputs")
    out = np.zeros(len(n), dtype=np.uint8)
    offsets = np.zeros(len(n) + 1, dtype=np.int32)
    np.cumsum(n, out=offsets[1:])
    status = fn(
        len(n),
        len(xyz),
        offsets,
        np.ascontiguousarray(xyz, np.float64),
        np.ascontiguousarray(pbc, np.uint8),
        np.ascontiguousarray(cell, np.float64),
        out,
    )
    if status:
        raise ValueError(f"Invalid image search status {status}")
    return out.astype(bool)


def near(frame, cutoff=0.5):
    """ASE lists both directions. Keep one per pair, including periodic images."""
    a = Atoms(
        numbers=frame["atomic_numbers"],
        positions=frame["positions_angstrom"],
        cell=frame["cell_angstrom"] or None,
        pbc=frame["pbc"],
    )
    i, j, d, images = neighbor_list("ijdS", a, cutoff + 2e-6, self_interaction=False)
    oriented = {}
    for x, y, r, m in zip(i.tolist(), j.tolist(), d.tolist(), images.tolist(), strict=True):
        if x == y and not any(m):
            raise ValueError("Included the site itself")
        delta = a.positions[y] - a.positions[x]
        for k, v in enumerate(m):
            delta += v * a.cell[k]
        distance = sum(t * t for t in delta.tolist())
        if not math.isclose(math.sqrt(distance), r, abs_tol=1e-10):
            raise ValueError("Incorrect nearest image")
        if distance <= cutoff * cutoff:
            oriented[x, y, *m] = round(math.sqrt(distance), 10)
    pairs = []
    for (x, y, u, v, w), r in sorted(oriented.items()):
        rev = (y, x, -u, -v, -w)
        if not math.isclose(oriented[rev], r, abs_tol=1e-9):
            raise ValueError("Missing reciprocal edge")
        if (x, y, u, v, w) < rev:
            pairs.append(dict(i=x, j=y, image=[u, v, w], a=a[x].symbol, b=a[y].symbol, angstrom=r))
    if len(pairs) * 2 != len(oriented):
        raise ValueError("Incomplete pair list")
    return pairs


def locate(fn, snapshot, split, batch):
    totals = Counter()
    rows = []
    next_at = 1_000_000
    batches = frame_batches(snapshot.root, split=split, batch_size=batch, sha256=snapshot.sha256)
    for b in batches:
        mask = screen(fn, s.arrays(b))
        totals.update(scanned=len(mask), candidates=int(mask.sum()))
        if mask.any():
            for q in b.filter(pa.array(mask)).to_pylist():
                pairs = near(q)
                if not pairs:
                    continue
                keys = (
                    "source",
                    "lock_id",
                    "frame_row",
                    "source_row",
                    "geometry_sha256",
                    "n_atoms",
                    "first",
                    "first_within_source",
                    "max_force_ev_a",
                    "method",
                )
                r = {k: q[k] for k in keys}
                r.update(split=split, has_forces=q["force_origin"] is not None, pairs=pairs)
                rows.append(r)
                totals.update(frames=1, pairs=len(pairs), first=int(q["first"]))
        if totals["scanned"] >= next_at:
            print(split, dict(totals), flush=True)
            next_at += 1_000_000
    return rows, dict(totals)


def recipe(snapshot):
    return dict(**s.pin(snapshot), scan=digest(SOURCE), prescreen=digest(C_FILE))


def load(folder, split, plan):
    stamp = json.loads((folder / f"{split}.json").read_bytes())
    data = gzip.decompress((folder / f"{split}.json.gz").read_bytes())
    if (
        stamp.get("spec") != plan
        or stamp.get("split") != split
        or hashlib.sha256(data).hexdigest() != stamp.get("sha256")
    ):
        raise ValueError("Changed source or measurements")
    return json.loads(data), stamp["counts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, default=Path("runs/close-pairs"))
    p.add_argument(
        "--splits",
        choices=s.SPLITS[:-1],
        nargs="+",
        default=["audit", "validation", "test", "train"],
    )
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.snapshot.resolve()):
        p.error("Keep output separate")
    args.out.mkdir(parents=True, exist_ok=True)
    pa.set_cpu_count(1)
    src = Snapshot(args.snapshot, sha256=args.sha256)
    spec = recipe(src)
    with kernel() as fn:
        for role in args.splits:
            stamp = args.out / f"{role}.json"
            if not stamp.exists():
                records, counts = locate(fn, src, role, args.batch)
                buf = json.dumps(records, allow_nan=False, separators=(",", ":")).encode()
                (args.out / f"{role}.json.gz").write_bytes(gzip.compress(buf, mtime=0))
                atomic_json(
                    stamp,
                    dict(
                        spec=spec, split=role, counts=counts, sha256=hashlib.sha256(buf).hexdigest()
                    ),
                )
            print(role, load(args.out, role, spec)[1], flush=True)
