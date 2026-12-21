"""Bounded, resumable LAMMPS label generation. A cache file is one complete bearing."""

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .catalog import catalog
from .geometry import Bearing, bonds, build
from .lammps import POTENTIAL_SHA256, PROBES, SAMPLES, Simulator, scan, scan_script

VERSION = "22 Jul 2025 - Update 3"


def identity(b: Bearing) -> str:
    h = hashlib.sha256()
    h.update(POTENTIAL_SHA256.encode())
    h.update(VERSION.encode())
    h.update(scan_script(b.shaft.size, b.shaft.n, 100, SAMPLES, PROBES).encode())
    for p in b.parts():
        h.update(p.numbers.tobytes())
        h.update(np.rint(p.xyz * 1e10).astype("<i8").tobytes())
    return h.hexdigest()


def read_cache(root: Path, b: Bearing):
    with np.load(root / f"{b.key}.npz", allow_pickle=False) as file:
        values = file["scan"]
        if (
            str(file["identity"]) != identity(b)
            or values.shape != (len(PROBES), SAMPLES, 5)
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Incompatible or invalid scan for {b.key}")
        return values


def _one(sim: Simulator, root: Path, b: Bearing):
    path = root / f"{b.key}.npz"
    if path.is_file():
        read_cache(root, b)
        return "cached"
    data = scan(sim, b)
    with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as tmp:
        np.savez(tmp, identity=identity(b), scan=data)
    Path(tmp.name).replace(path)
    return "created"


def generate(root: Path, jobs: int, split=None, limit=None):
    if jobs < 1 or (limit is not None and limit < 1):
        raise ValueError("jobs and limit must be positive")
    sim = Simulator.local()
    import subprocess

    version = subprocess.check_output([str(sim.binary), "-h"], text=True).strip().splitlines()[0]
    if VERSION not in version:
        raise ValueError(f"Use LAMMPS {VERSION} to reproduce the release, received {version}")
    root.mkdir(parents=True, exist_ok=True)
    items = list(catalog(split))
    random.Random(2026).shuffle(items)
    items = items[:limit]
    for tube in {t for b in items for t in (b.shaft, b.sleeve)}:
        bonds(build(tube))
    errors = {}
    counts = {"cached": 0, "created": 0}
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_one, sim, root, b) for b in items]
        for i, (b, job) in enumerate(zip(items, futures, strict=True), 1):
            try:
                counts[job.result()] += 1
            except Exception as err:
                errors[b.key] = str(err)
                print(f"Failed {b.key}: {err}", flush=True)
                if len(errors) >= 5:
                    for f in futures:
                        f.cancel()
                    raise
            if i == 1 or i % 50 == 0 or i == len(items):
                elapsed = time.monotonic() - start
                print(
                    f"{i}/{len(items)} {counts} {len(errors)} failed in {elapsed:.1f}s", flush=True
                )
    if errors:
        raise RuntimeError(json.dumps(errors, indent=2))
