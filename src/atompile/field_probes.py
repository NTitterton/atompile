"""Align the two MP real-space grids by cell and periodic image, with bounded JSON reads."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .fetch import BLOCK, atomic_json, check_receipt, digest
from .paired import CREDIT, TERMS, plan
from .records import SYMBOLS
from .tasks import composition, neighbors, split_for

SCHEMA = pa.schema(
    {
        "task_id": pa.string(),
        "split": pa.string(),
        "group": pa.string(),
        "elf_sha256": pa.string(),
        "chg_sha256": pa.string(),
        "cell_angstrom": pa.list_(pa.list_(pa.float64())),
        "atomic_numbers": pa.list_(pa.uint8()),
        "fractional": pa.list_(pa.list_(pa.float64())),
        "electrons": pa.float64(),
        "moment": pa.float64(),
        "elf_shape": pa.list_(pa.int32()),
        "chg_shape": pa.list_(pa.int32()),
        "pairs": pa.list_(pa.list_(pa.int32())),
        "image": pa.list_(pa.list_(pa.int16())),
        "distance_angstrom": pa.list_(pa.float32()),
        "rho_mid_e_a3": pa.list_(pa.float32()),
        "spin_mid_e_a3": pa.list_(pa.float32()),
        "elf_mid_first": pa.list_(pa.float32()),
        "elf_mid_second": pa.list_(pa.float32()),
        "rho_negative_fraction": pa.float64(),
        "negative_midpoints": pa.int32(),
    },
    metadata={
        b"source": CREDIT.encode(),
        b"terms": TERMS.encode(),
        b"use": b"local research only, excluded from release and training",
        b"labels": b"ELF arrays in stored order. Preserve signs of pseudocharge.",
        b"image": b"add lattice image to the second fractional coordinate",
    },
)


def read(path, task_id, *, limit=512 * BLOCK):
    # MSON names are data. Never load Python objects or import a module from an archive.
    with gzip.open(path) as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Grid exceeds decoded size limit")
    obj = json.loads(data)
    if obj["task_id"] != task_id:
        raise ValueError("Wrong task ID inside grid")
    body = obj["data"]
    structure = body["poscar"]["structure"]
    cell = np.asarray(structure["lattice"]["matrix"], dtype=float)
    if cell.shape != (3, 3) or not np.isfinite(cell).all() or abs(np.linalg.det(cell)) < 1e-5:
        raise ValueError("Invalid lattice")
    sites = structure["sites"]
    if not 1 <= len(sites) <= 512:
        raise ValueError("Cell outside supported range")
    z = []
    for site in sites:
        atom = site["species"]
        if len(atom) != 1 or atom[0]["occu"] != 1 or atom[0]["element"] not in SYMBOLS[1:]:
            raise ValueError("Unsupported site occupancy or element")
        z.append(SYMBOLS.index(atom[0]["element"]))
    abc = np.asarray([p["abc"] for p in sites], dtype=float)
    xyz = np.asarray([p["xyz"] for p in sites], dtype=float)
    if (
        abc.shape != (len(z), 3)
        or not np.isfinite(abc).all()
        or xyz.shape != abc.shape
        or not np.allclose(abc @ cell, xyz, atol=1e-4, rtol=1e-6)
    ):
        raise ValueError("Inconsistent coordinates")
    grids = body["data"]
    if set(grids) not in ({"total"}, {"total", "diff"}):
        raise ValueError("Unrecognized field components")
    arrays = {}
    for k, v in grids.items():
        a = np.asarray(v["data"], dtype=np.float64)
        if a.ndim != 3 or min(a.shape) < 2 or not np.isfinite(a).all():
            raise ValueError("Invalid 3D grid")
        arrays[k] = a
    if "diff" in arrays and arrays["diff"].shape != arrays["total"].shape:
        raise ValueError("Spin grid shape mismatch")
    return cell, z, abc, arrays


def image_pairs(cell, abc, *, cutoff=4.0, limit=256):
    """Undirected nearby pairs including self-images, sorted by distance."""
    xyz = abc @ cell
    inv = np.linalg.inv(cell)
    row = {"positions_angstrom": xyz, "pbc": [True] * 3, "cell_angstrom": cell}
    found = {}
    for i in range(len(xyz)):
        data = neighbors(row, i, cutoff=cutoff, limit=64)
        if data is None:
            raise ValueError("Invalid periodic distances")
        js, displacements, distances = data
        shifts = np.rint(displacements @ inv - (abc[js] - abc[i])).astype(np.int32)
        for j, shift, r in zip(js, shifts, distances, strict=True):
            tag = min((i, j, *shift), (j, i, *(-shift)))
            found[tag] = float(r)
    if not found:
        raise ValueError("No neighbors in radius")
    chosen = sorted(found, key=lambda k: (found[k], k))[:limit]
    points = np.asarray(chosen, dtype=np.int32)
    pairs, image = points[:, :2], points[:, 2:]
    p, q = abc[pairs[:, 0]], abc[pairs[:, 1]] + image
    distance = np.linalg.norm((q - p) @ cell, axis=1)
    if not np.allclose(distance, [found[k] for k in chosen], atol=1e-5, rtol=0):
        raise ValueError("Inconsistent periodic image")
    return pairs, image, distance, 0.5 * (p + q)


def interpolate(grid, fractional):
    """Pymatgen's serialized arrays are indexed by [ix,iy,iz] on both grids."""
    if grid is None:
        return None
    p = np.remainder(fractional, 1.0) * np.array(grid.shape)
    ijk = np.floor(p).astype(np.int64)
    frac = p - ijk
    value = np.zeros(len(p))
    for corner in np.ndindex(2, 2, 2):
        address = tuple(((ijk + corner) % grid.shape).T)
        value += grid[address] * np.where(corner, frac, 1 - frac).prod(axis=1)
    return value


def probe(elf_path, chg_path, task_id):
    c, z, f, elf = read(elf_path, task_id)
    d, y, g, chg = read(chg_path, task_id)
    if (
        z != y
        or not np.allclose(c, d, atol=1e-5, rtol=0)
        or not np.allclose(f - g, np.rint(f - g), atol=1e-5, rtol=0)
    ):
        raise ValueError("Different ELF and CHG structures")
    if any(a.min() < -0.0001 or a.max() > 1.0001 for a in elf.values()):
        raise ValueError("ELF lies outside unit interval")
    volume = abs(np.linalg.det(c))
    charge = chg["total"]
    n = charge.mean(dtype=np.float64)
    if n <= 0 or abs(n - round(n)) > 0.03:
        raise ValueError("Nonintegral or absent charge")
    pairs, images, distances, mid = image_pairs(c, f)
    group = composition(z)
    density = interpolate(charge, mid) / volume
    spin = chg.get("diff")
    return {
        "task_id": task_id,
        "group": group,
        "split": split_for(group),
        "atomic_numbers": z,
        "cell_angstrom": c.tolist(),
        "fractional": f.tolist(),
        "electrons": n,
        "moment": spin.mean(dtype=np.float64) if spin is not None else None,
        "chg_shape": charge.shape,
        "elf_shape": elf["total"].shape,
        "pairs": pairs.tolist(),
        "image": images.tolist(),
        "distance_angstrom": distances,
        "rho_mid_e_a3": density,
        "spin_mid_e_a3": interpolate(spin, mid) / volume if spin is not None else None,
        "elf_mid_first": interpolate(elf["total"], mid),
        "elf_mid_second": interpolate(elf.get("diff"), mid),
        "rho_negative_fraction": (charge < 0).mean(),
        "negative_midpoints": int((density < 0).sum()),
    }


def _convert(args):
    raw, pair = args
    e, c = pair
    er, cr = (check_receipt(o, o.local(raw), rehash=True) for o in pair)
    try:
        result = probe(e.local(raw), c.local(raw), e.id)
    except (ValueError, KeyError, IndexError, TypeError, EOFError, gzip.BadGzipFile) as exc:
        return None, {"id": e.id, "reason": str(exc)[:110], "elf": er.sha256, "chg": cr.sha256}
    return {**result, "elf_sha256": er.sha256, "chg_sha256": cr.sha256}, None


def convert(lock: Path, start, count, workers):
    if not 1 <= workers <= 4:
        raise ValueError("Use one to four bounded grid readers")
    raw = lock.parent / "raw"
    out = lock.parent / "views"
    out.mkdir(exist_ok=True, parents=True)
    chosen = plan(lock, start, count)
    signature = hashlib.sha256()
    for filename in ("field_probes.py", "paired.py", "tasks.py", "fetch.py"):
        signature.update(Path(__file__).with_name(filename).read_bytes())
    signature.update(digest(lock).encode())
    version = signature.hexdigest()
    total = Counter()
    # Arrow and BLAS may already have worker threads on Linux. Never inherit
    # their mutexes via fork when a caller has started a multithreaded scan.
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for base in range(0, len(chosen), 128):
            group = chosen[base : base + 128]
            stem = f"{start + base:06d}-{len(group):03d}-{version[:16]}"
            target = out / (stem + ".parquet")
            log = out / (stem + ".json")
            if target.exists() and log.exists():
                info = json.loads(log.read_bytes())
                if info["sha256"] != digest(target) or info["version"] != version:
                    raise ValueError("Changed field view")
            else:
                rows = []
                failures = []
                for row, err in pool.map(_convert, [(raw, p) for p in group]):
                    if err:
                        failures.append(err)
                    else:
                        rows.append(row)
                tmp = target.with_suffix(f".{os.getpid()}.tmp")
                pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp, compression="zstd")
                tmp.replace(target)
                info = dict(
                    version=version,
                    sha256=digest(target),
                    counts=dict(
                        records=len(rows),
                        rejected=len(failures),
                        bytes=sum(a.size + b.size for a, b in group),
                        pairs=sum(len(row["pairs"]) for row in rows),
                        negative=sum(row["negative_midpoints"] for row in rows),
                    ),
                    failures=failures,
                )
                atomic_json(log, info)
            total.update(info["counts"])
            print(stem, dict(total), flush=True)
    return dict(total)
