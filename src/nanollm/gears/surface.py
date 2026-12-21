"""Sample the inter-rotor field over the entire repeat of two as-built gears."""

from __future__ import annotations

import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .parts import Mesh

# Axial distance is measured along the shaft. Span is the transverse axis spacing.
# The bounds include both jammed and unmeshed placements for comparison.
LOW = {
    "P6-P6": 30.6,
    "B8-B8": 57.0,
    "S8-S8": 57.2,
    "S8-S16": 78.0,
    "B8-S16": 77.2,
    "S16-S16": 97.2,
    "S8-H16": 77.6,
    "S16-S32": 138.8,
    "B8-S8": 57.2,
    "H16-S16": 97.2,
}
ROOT = Path(".local/meshes")
STEPS = 12
DEVIATION = np.arange(-24, 25) * 0.015
AXIAL = np.arange(-6, 7, dtype=float)
CLOCKS = (0, 1, 3)


@dataclass(frozen=True)
class Grid:
    mesh: Mesh
    clock: int
    samples: int = STEPS

    def __post_init__(self):
        if not 0 <= self.clock < math.gcd(self.mesh.driver.teeth, self.mesh.follower.teeth):
            raise ValueError("Duplicate or invalid gear indexing")
        if self.samples < 4:
            raise ValueError("Need at least four angles per tooth")

    @property
    def key(self):
        return f"{self.mesh.key}-k{self.clock}"

    @property
    def span(self):
        return np.round(
            LOW[self.mesh.key] + np.arange(25) * (0.15 if self.mesh.key == "P6-P6" else 0.25), 4
        )

    @property
    def turn(self):
        count = math.lcm(self.mesh.driver.teeth, self.mesh.follower.teeth)
        return np.arange(count * self.samples) / self.samples

    @property
    def shape(self):
        return (len(AXIAL), len(self.turn), len(DEVIATION), 8)

    def poses(self, span, axial, scale=1.0):
        poses = self.mesh.poses(self.turn[:, None], self.clock + DEVIATION[None, :], span, axial)
        return self.mesh.contacts(poses, scale=scale)

    def folder(self, root=ROOT):
        h = hashlib.sha256()
        for source in ("parts.py", "contact.c"):
            h.update(Path(__file__).with_name(source).read_bytes())
        for rotor in (self.mesh.driver, self.mesh.follower):
            h.update(rotor.origin.encode())
            h.update(np.ascontiguousarray(rotor.atoms.xyz, dtype="<f8").tobytes())
            h.update(rotor.atoms.numbers.tobytes())
        for arr in (AXIAL, DEVIATION, self.span, self.turn):
            h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
        h.update(b"rotors-v1")
        return root / (self.key + "-" + h.hexdigest()[:12])

    def evaluate(self, root, workers):
        """Resume per spacing, replacing each file only once all axial trials succeed."""
        folder = self.folder(root)
        folder.mkdir(parents=True, exist_ok=True)

        def compute(i):
            dest = folder / f"{i:02d}.npy"
            if dest.exists():
                data = np.load(dest, mmap_mode="r", allow_pickle=False)
                if (
                    data.shape != self.shape
                    or data.dtype != np.float32
                    or not np.isfinite(data).all()
                ):
                    raise ValueError(f"Corrupt cached grid {dest}")
                return False
            tmp = dest.with_suffix(f".{os.getpid()}.partial")
            data = np.empty(self.shape, dtype=np.float32)
            for j, z in enumerate(AXIAL):
                data[j] = self.poses(self.span[i], z)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite scan for {dest}")
            with tmp.open("wb") as f:
                np.save(f, data, allow_pickle=False)
            tmp.replace(dest)
            return True

        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = [pool.submit(compute, i) for i in range(len(self.span))]
            for job in as_completed(active):
                yield job.result()

    def data(self, root=ROOT):
        folder = self.folder(root)
        for i in range(len(self.span)):
            data = np.load(folder / f"{i:02d}.npy", allow_pickle=False, mmap_mode="r")
            if data.shape != self.shape or not np.isfinite(data).all():
                raise ValueError("Invalid torque surface")
            yield data
