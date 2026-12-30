"""Reduced contact fields and physical quantities for screening candidate gear patterns."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import indexed_motion as sim

p, m = sim.p, sim.p.m


@dataclass(frozen=True)
class Properties:
    inertia: float
    change: float

    @property
    def ok(self):
        return self.change <= m.c.MAX_DRIFT


@dataclass(frozen=True)
class Reference:
    values: np.ndarray
    offset: np.ndarray
    inertia: float
    shifts: np.ndarray
    increments: np.ndarray


def moment(atoms):
    mass = np.where(atoms.numbers == 1, 1008, 12011)
    return float(mass @ np.sum(atoms.xyz[:, :2] ** 2, axis=1)) / 1000


@lru_cache(maxsize=1)
def reference():
    baseline = m.design(m.decode(0))
    parts = p.partition()
    m.verify_atoms(baseline, parts)
    finished = baseline.machine.follower
    band = np.array([[moment(block[code]) for code in m.MASKS] for block in parts[1]])
    if band.shape != (16, 4):
        raise ValueError("Incomplete set of tooth choices")
    return Reference(
        sim.parameters(baseline.machine),
        m.total_shift(baseline),
        finished.inertia,
        m.moments(parts) / m.c.mass(finished.atoms),
        band - band[:, :1],
    )


def properties(name):
    p.number(name)
    ref = reference()
    index = np.arange(16), np.array(list(map(int, name)))
    inertia = ref.inertia + ref.increments[index].sum()
    shift = ref.offset + ref.shifts[index].sum(0)
    return Properties(float(inertia), float(np.linalg.norm(shift)))


def params(name, *, rebuild=False):
    desc = properties(name)
    if not desc.ok:
        raise ValueError("Unbalanced candidate")
    if rebuild:
        machine, info = p.assembly(name)
        if (
            not p.eligible(name)
            or abs(info["total_change_A"] - desc.change) > 1e-10
            or abs(desc.inertia - machine.follower.inertia) > 1e-6
            or info["mass_mDa"] != m.MASS
        ):
            raise ValueError("Full assembly disagrees with first or second moment")
        return sim.parameters(machine)
    row = reference().values.copy()
    row[1] = desc.inertia * sim.dynamics.INERTIA_CONVERSION
    return row


@dataclass(frozen=True)
class Reduced:
    blocks: tuple
    step: int
    lag: int

    def prepare(self, name):
        return sim.convert(sim.combine(self.blocks, name, self.step, self.lag))

    def simulate(self, name, interval, codes, *, rebuild=False):
        settings = params(name, rebuild=rebuild)
        return sim.drive(self.prepare(name), settings, interval, codes)


def reduce_fields(blocks, step, lag):
    """Drop angles and lags the native summation would skip, preserving addition order."""
    sim.shape(step, lag)
    if len(blocks) != sim.src.BLOCKS:
        raise ValueError("Expected all input angles")
    if step == lag == 1:
        return Reduced(tuple(blocks), step, lag)
    data = []
    for base, address, patch in blocks:
        keep = (address[:, 0] % step == 0) & (address[:, 2] % lag == 0)
        data.append((base, address[keep], patch[keep]))
    return Reduced(tuple(data), step, lag)
