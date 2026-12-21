"""Count local C-H-C triangles in every row of AtomPile Carbon, including periodic images."""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import io
import json
import subprocess
import tempfile
from array import array
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.records import as_numpy, exact_shape, lens
from atompile.snapshot import Snapshot

CFG = Path("configs/contact-coverage.json")
TARGETS = Path("examples/contacts")
SOURCE = Path(__file__).with_suffix(".c")
COLUMNS = ("source", "atomic_numbers", "positions_angstrom", "cell_angstrom", "pbc")
SCALE = 1_000_000


@contextmanager
def kernel():
    with tempfile.TemporaryDirectory(prefix="atompile-pairs-") as folder:
        path = Path(folder) / "nearest.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-ffp-contract=off",
                "-shared",
                str(SOURCE.resolve()),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
        scan = lib.carbon_pairs
        scan.restype = ctypes.c_int
        ptr = np.ctypeslib.ndpointer
        scan.argtypes = (
            [ctypes.c_int32] * 3
            + [ctypes.c_double]
            + [
                ptr(dtype=t, ndim=n, flags="C_CONTIGUOUS")
                for t, n in (
                    (np.int32, 1),
                    (np.int16, 1),
                    (np.float64, 2),
                    (np.uint8, 2),
                    (np.float64, 3),
                    (np.int32, 2),
                )
            ]
        )
        yield scan


def search(scan, lengths, z, pos, pbc, cell, radius):
    n = len(lengths)
    if (
        not 0 < n < 2**31
        or lengths.shape != (n,)
        or lengths.dtype.kind not in "iu"
        or not (0 < len(z) < 2**31 and np.all((lengths > 0) & (lengths <= len(z))))
        or int(np.sum(lengths, dtype=np.int64)) != len(z)
        or z.shape != (len(z),)
        or pos.shape != (len(z), 3)
        or cell.shape != (n, 3, 3)
        or pbc.shape != (n, 3)
        or not np.all((z == 1) | (z == 6))
        or not np.isfinite(pos).all()
        or not np.isfinite(cell).all()
        or not np.all((pbc == 0) | (pbc == 1))
    ):
        raise ValueError("Invalid carbon arrays")
    starts = np.empty(n + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    out = np.empty((np.count_nonzero(z == 1), 14), dtype=np.int32)
    status = scan(
        n,
        len(z),
        len(out),
        radius,
        starts,
        np.ascontiguousarray(z, dtype=np.int16),
        np.ascontiguousarray(pos, dtype=np.float64),
        np.ascontiguousarray(pbc, dtype=np.uint8),
        np.ascontiguousarray(cell, dtype=np.float64),
        out,
    )
    if status:
        raise ValueError(f"Carbon image search failed with status {status}")
    return out


def arrays(batch):
    ns = lens(batch["atomic_numbers"])
    p = batch["pbc"]
    cell = batch["cell_angstrom"]
    xyz = batch["positions_angstrom"]
    if not (
        exact_shape(xyz, ns)
        and np.all(lens(p) == 3)
        and not p.flatten().null_count
        and not batch["atomic_numbers"].flatten().null_count
    ):
        raise ValueError("Invalid number of sites or coordinates")
    periodic = as_numpy(p.flatten()).reshape(-1, 3)
    size = lens(cell)
    if not (
        exact_shape(cell, size) and np.all((size == 3) | ((size == 0) & ~periodic.any(axis=1)))
    ):
        raise ValueError("Invalid cells")
    lattice = np.zeros((len(batch), 3, 3))
    lattice[size == 3] = as_numpy(cell.flatten().flatten()).reshape(-1, 3, 3)
    return (
        ns,
        as_numpy(batch["atomic_numbers"].flatten()),
        as_numpy(xyz.flatten().flatten()).reshape(-1, 3),
        periodic,
        lattice,
    )


def targets(cfg):
    if cfg["precision_angstrom"] != 1 / SCALE:
        raise ValueError("The search uses integer microangstroms")
    result = {}
    for item in cfg["references"]:
        path = TARGETS / item["file"]
        h = item["center"]
        z = np.loadtxt(path, skiprows=2, dtype=str, usecols=(0,))
        p = np.loadtxt(path, skiprows=2, usecols=(1, 2, 3))
        d = np.linalg.norm(p - p[h], axis=1)
        a, b = np.argsort(np.where(z == "C", d, np.inf), kind="stable")[:2]
        if (
            len(z) != 57
            or z[h] != "H"
            or d[b] + max(cfg["thresholds_angstrom"]) >= cfg["radius_angstrom"]
        ):
            raise ValueError("Unexpected reference")
        lengths = [d[a], d[b], np.linalg.norm(p[a] - p[b])]
        result[path.stem] = dict(
            sha256=digest(path),
            center=h,
            carbons=[int(a), int(b)],
            edges=[int(np.floor(x * SCALE + 0.5)) for x in lengths],
        )
    return result


def label(um):
    return f"{um // 1000:03d}"


def columns(cfg, refs):
    limits = [round(x * SCALE) for x in cfg["thresholds_angstrom"]]
    names = [
        "frames",
        "atoms",
        "hydrocarbon_frames",
        "hydrogen",
        "periodic_hydrogen",
        "two_carbon",
        "near_tie",
        "short_pair",
        "short_pair_frames",
    ]
    for ref in refs:
        for t in limits:
            names += [ref + "_" + label(t) + suffix for suffix in ("", "_frames", "_ties")]
    return limits, names


def add(rows, offset, mask, periodic, ns, bucket, cfg, refs, limits):
    counts = bucket["counts"]
    counts.update(frames=int(mask.sum()), atoms=int(ns[mask].sum()))
    if not len(rows):
        return
    frame = rows[:, 0]
    frames = np.unique(frame)
    bucket["frames"].extend((frames + offset).tolist())
    counts.update(
        hydrogen=len(rows),
        hydrocarbon_frames=len(frames),
        periodic_hydrogen=int(periodic[frame].sum()),
    )
    valid = rows[rows[:, 11] >= 0]
    if not len(valid):
        return
    near = (valid[:, 13] >= 0) & (
        valid[:, 13] - valid[:, 11] <= round(cfg["near_tie_angstrom"] * SCALE)
    )
    two = valid[:, 11] <= round(cfg["pair_cutoff_angstrom"] * SCALE)
    counts.update(
        two_carbon=len(valid),
        near_tie=int(near.sum()),
        short_pair=int(two.sum()),
        short_pair_frames=len(np.unique(valid[two, 0])),
    )
    for name, target in refs.items():
        dist = np.abs(valid[:, 10:13] - np.asarray(target["edges"], dtype=np.int32)).max(axis=1)
        for t in limits:
            hit = dist <= t
            key = name + "_" + label(t)
            counts[key] += int(hit.sum())
            counts[key + "_frames"] += len(np.unique(valid[hit, 0]))
            counts[key + "_ties"] += int(np.count_nonzero(near & hit))
        i = int(dist.argmin())
        best = bucket["best"].get(name)
        if best is None or dist[i] < best["error"]:
            record = valid[i].tolist()
            record[0] += offset
            bucket["best"][name] = dict(error=int(dist[i]), record=record)


def census(data, split, scan, cfg, refs, limits, batch_size):
    groups = {}
    offset = 0
    output = hashlib.sha256()
    for batch in data.batches("carbon_forces", split, columns=COLUMNS, batch_size=batch_size):
        ns, z, p, b, c = arrays(batch)
        results = search(scan, ns, z, p, b, c, cfg["radius_angstrom"])
        source = batch["source"].dictionary_encode()
        codes = source.indices.to_numpy()
        for i, s in enumerate(source.dictionary.to_pylist()):
            group = groups.setdefault(s, dict(counts=Counter(), frames=array("i"), best={}))
            mask = codes == i
            add(
                results[mask[results[:, 0]]],
                offset,
                mask,
                b.any(axis=1),
                ns,
                group,
                cfg,
                refs,
                limits,
            )
        results[:, 0] += offset
        output.update(results.astype("<i4", copy=False).tobytes())
        offset += len(batch)
    check = load_carbon()[split]
    counts = sum((g["counts"] for g in groups.values()), Counter())
    if (
        offset != check["frames"]
        or counts["atoms"] != check["atoms"]
        or counts["hydrogen"] != check["atoms"] - check["carbon"]
    ):
        raise ValueError("Carbon population mismatch")
    sample = {}
    for name, g in groups.items():
        seq = g.pop("frames")
        if seq:
            sample[name] = sorted({seq[0], seq[len(seq) // 2], seq[-1]})
    return dict(counts=counts, groups=groups, examples=sample, observations=output.hexdigest())


def load_carbon():
    return json.loads(Path("reports/carbon.json").read_bytes())["splits"]


def table(result):
    _, cols = columns(result["settings"], result["references"])
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["split", "source", *cols])
    for split, part in result["splits"].items():
        for name, g in sorted(part["groups"].items()):
            writer.writerow([split, name, *(g["counts"].get(k, 0) for k in cols)])
    return buf.getvalue()


def run(root, batch_size):
    cfg = json.loads(CFG.read_bytes())
    refs = targets(cfg)
    limits, _ = columns(cfg, refs)
    data = Snapshot(root, sha256=cfg["carbon"])
    result = dict(settings=cfg, references=refs, distances="microangstrom", splits={})
    with kernel() as scan:
        for name in ("train", "validation", "test", "audit"):
            rec = census(data, name, scan, cfg, refs, limits, batch_size)
            print(name, rec["counts"]["hydrogen"], rec["observations"], flush=True)
            result["splits"][name] = rec
    result.update(kernel=digest(SOURCE), reader=digest(Path(__file__)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.root.resolve()):
        parser.error("Choose a separate report directory")
    result = run(args.root, args.batch_size)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "contact-coverage.csv").write_text(table(result))
    atomic_json(args.out / "contact-coverage.json", result)
