"""Reconstruct an edit menu and scan tooth contacts without using any motion grades."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
from pathlib import Path

import joint_records as rec
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import carve, joint, parts, surface, turn_live
from nanollm.gears.tournament import fingerprint

ROOT = Path("runs/joint/scans")
REPORT = Path("reports/joint-scans.json")
SLAB = (13, 192, 49, 8)


def spec():
    files = [Path(m.__file__) for m in (joint, carve, parts, surface, turn_live, rec)]
    files.extend((Path(__file__), Path(parts.__file__).with_name("contact.c")))
    return dict(
        protocol=joint.PIN,
        menu=joint.MENU_PIN,
        source={f.name: digest(f) for f in files},
        shape=list(SLAB),
        channels=list(parts.OBSERVABLES),
        type="<f4",
    )


def setup():
    return dict(
        **spec(),
        machine=platform.machine(),
        system=platform.system(),
        contact=digest(parts.LIBRARY),
        numpy=np.__version__,
    )


def tasks():
    return [(m, k, i) for m in range(joint.N) for k in surface.CLOCKS for i in range(25)]


def basename(key):
    m, k, i = key
    return f"{m:02d}-{k}-{i:02d}"


def check(data):
    if (
        data.shape != SLAB
        or data.dtype != np.dtype("<f4")
        or not data.flags.c_contiguous
        or not np.isfinite(data).all()
        or np.any(data[..., 6:] < 0)
    ):
        raise ValueError("Incomplete or invalid contact measurements")
    return data


def measure(grid, i):
    value = np.empty(SLAB, dtype="<f4")
    for j, z in enumerate(surface.AXIAL):
        value[j] = grid.poses(grid.span[i], z)
    return check(value)


def slab(root, key, grid, context, create):
    base = basename(key)
    dest = root / (base + ".npy")
    receipt = root / (base + ".json")
    if create and not receipt.exists():
        if shutil.disk_usage(root).free < 12_000_000_000:
            raise OSError("Leave 12 GB free for the remaining work")
        value = measure(grid, key[2])
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        with tmp.open("wb") as fp:
            np.save(fp, value, allow_pickle=False)
        tmp.replace(dest)
        atomic_json(receipt, dict(slot=list(key), context=context, file=digest(dest)))
    meta = rec.load(receipt)
    if meta != dict(slot=list(key), context=context, file=digest(dest)):
        raise ValueError(f"Changed or misfiled slab {base}")
    check(np.load(dest, mmap_mode="r", allow_pickle=False))
    return meta["file"]


def verified(root=ROOT):
    """Check the archive and solver identity without requiring the original shared object."""
    meta = rec.load(root / "run.json")
    report = rec.load(REPORT)
    if (
        {k: meta[k] for k in spec()} != spec()
        or report["plan"] != meta
        or len(report["files"]) != len(tasks())
        or report["content"] != fingerprint(report["files"])
    ):
        raise ValueError("Different joint scan")
    return report


def field(root, report, m, k):
    if k not in surface.CLOCKS or not 0 <= m < joint.N:
        raise ValueError("Unknown scan")
    data = np.empty((25, *SLAB), dtype="<f4")
    for i in range(25):
        base = basename((m, k, i))
        path = root / (base + ".npy")
        if digest(path) != report["files"][base]:
            raise ValueError("Mismatched contact field")
        data[i] = check(np.load(path, allow_pickle=False))
    return data


def run(root, workers):
    meta = setup()
    grids = {
        (m, k): joint.scan(cuts, k)
        for m, cuts in enumerate(joint.catalog())
        for k in surface.CLOCKS
    }
    if any(joint.shape(g) != (25, *SLAB) for g in grids.values()):
        raise ValueError("Incorrect surface settings")
    context = fingerprint(meta)

    def one(job, create):
        return slab(root, job, grids[job[:2]], context, create)

    names = tasks()
    results = rec.collect(root, meta, names, one, workers)
    if workers:
        return
    if (
        len(list(root.glob("*.npy"))) != len(names)
        or len(list(root.glob("*.json"))) != len(names) + 1
    ):
        raise ValueError("Unexpected additional fields")
    hashes = {basename(key): h for key, h in zip(names, results, strict=True)}
    if len(set(results)) != len(names):
        raise ValueError("Duplicated slab")
    report = dict(
        plan=meta,
        content=fingerprint(hashes),
        files=hashes,
        poses=int(len(names) * np.prod(SLAB[:-1])),
    )
    rec.ensure(REPORT, report, True)
    print(report["poses"], report["content"], digest(REPORT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument(
        "--source", type=Path, help="Rebuild the ballot count from the AtomPile v1 dataset"
    )
    a.add_argument("--workers", type=int, choices=range(1, 13))
    a.add_argument("--verify", action="store_true")
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    if args.source:
        book = joint.book(joint.ballots(args.source / "provenance/retrofit"))
        rec.ensure(joint.MENU, book, True)
        print(joint.catalog())
    else:
        run(args.root, args.workers or 0)
