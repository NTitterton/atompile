"""A finite table of static load tests over the indexed H16 follower.

Use the same force kernel, units and angular convention as the launch
experiments. Only local contact terms split. Follower inertia and the
root selection do not split, and cannot be optimized tooth by tooth.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from atompile import tooth_patterns as ring
from atompile.fetch import digest
from nanollm import mechanics

from . import mixed_teeth as m

parts, c = m.f.parts, m.c
TORQUE = mechanics.EV_TO_PN_NM
FORCE = mechanics.EV_PER_ANGSTROM_TO_NN
SPEC = Path("configs/mixed-teeth.json")
PIN = "6ac8b30fbd6c4d8190efb0eb3b3724a3ef0d0f1e9ae9118074dd8d82c70fb9f6"
INVENTORY = Path("reports/mixed-teeth.json")
TERMS = Path("reports/tooth-loading.json.gz")
SUMMARY = Path("reports/tooth-loading.json")
STOPS = ("no seat", "endpoint", "no bracket", "unstable", "gap", "phase", "support")
SIGNS = (1, -1)


@lru_cache(maxsize=1)
def settings():
    if digest(SPEC) != PIN:
        raise ValueError("Changed load plan")
    v = m.s.read(SPEC)
    if (
        v["masks"] != list(m.MASKS)
        or v["periods"] != list(ring.PERIODS)
        or v["source"] != m.f.PIN
        or v["body"] != m.BODY
        or v["inventory"] != digest(INVENTORY)
        or v["full_turn_pitches"] != m.N
        or m.N != ring.N
        or v["scale"] != 1
        or m.f.settings()["loads_pN_nm"][2] != v["load_pN_nm"]
        or any(
            m.f.settings()[k] != v[k]
            for k in ("register", "span_A", "axial_A", "pitch_ps", "support_nN")
        )
    ):
        raise ValueError("Different tooth inventory or starting conditions")
    return v


def lag_grid(refine=False):
    v = settings()
    width = v["lag_max"]
    grid = np.linspace(-width, width, v["refine_points" if refine else "lag_points"])
    grid[len(grid) // 2] = 0.0
    return grid


def coordinates(mesh, turn, lag):
    v = settings()
    return mesh.poses(turn, v["register"] + np.asarray(lag), v["span_A"], v["axial_A"])


def torque(sign):
    if type(sign) is not int or sign not in SIGNS:
        raise ValueError("Expected a load sign")
    return sign * settings()["load_pN_nm"]


def support(field):
    return float(np.linalg.norm(field[1:4]) * FORCE)


@dataclass(frozen=True)
class Point:
    reason: str | None
    lag: float | None = None
    input_pN_nm: float | None = None
    ticks: int | None = None
    gap: float | None = None
    support_nN: float | None = None
    imbalance_pN_nm: float | None = None

    def entry(self):
        return self.reason if self.reason is not None else self.ticks


def reading(lag, field, sign):
    v = settings()
    field = np.asarray(field)
    if field.shape != (8,) or not np.isfinite(field).all() or not np.isfinite(lag):
        raise ValueError("Corrupt equilibrium")
    load = torque(sign)
    needed = -float(field[4]) * TORQUE
    gap = float(field[7])
    reaction = support(field)
    flag = None
    if gap < v["limit_gap"]:
        flag = "gap"
    elif abs(lag) > v["limit_phase"]:
        flag = "phase"
    elif reaction > v["support_nN"]:
        flag = "support"
    return Point(
        flag,
        float(lag),
        needed,
        round((needed - load / 2) * v["drive_ticks_per_pN_nm"]),
        gap,
        reaction,
        float(field[5]) * TORQUE + load,
    )


def bracket(lags, fields, sign, period):
    """Return a left grid index per curve, or a negative stop code."""
    v = settings()
    lags, fields = np.asarray(lags), np.asarray(fields)
    if (
        lags.ndim != 1
        or len(lags) < 3
        or len(lags) % 2 != 1
        or lags[len(lags) // 2] != 0
        or not np.isfinite(lags).all()
        or not (np.diff(lags) > 0).all()
        or fields.ndim != 3
        or fields.shape[1:] != (len(lags), 8)
        or not len(fields)
        or not np.isfinite(fields).all()
        or not np.isfinite(period)
        or period <= 0
    ):
        raise ValueError("Expected finite contact scans through zero lag")
    load = torque(sign) / TORQUE
    mid = len(lags) // 2
    energy = fields[:, :, 0]
    ok = (energy < v["seat_energy_eV"]) & (fields[:, :, 7] > v["seat_gap"])
    ok[:, mid:] = np.logical_and.accumulate(ok[:, mid:], axis=1)
    ok[:, mid::-1] = np.logical_and.accumulate(ok[:, mid::-1], axis=1)
    rows = np.arange(len(fields))
    best = np.argmin(np.where(ok, energy - load * period * lags, np.inf), axis=1)
    j = np.clip(best, 1, len(lags) - 2)
    net = fields[:, :, 5] + load
    lo = j - (net[rows, j] <= 0)
    # Both neighbours must be in the connected seat. Use the nearer
    # crossing to the sampled minimum if it falls exactly on a grid point.
    shape = ok[rows, j - 1] & ok[rows, j + 1] & (net[rows, j - 1] >= 0) & (net[rows, j + 1] <= 0)
    slope = net[rows, lo] > net[rows, lo + 1]
    return np.select([~ok[:, mid], best != j, ~shape, ~slope], [-1, -2, -3, -4], lo)


def interpolate(lags, fields, sign, period):
    left = bracket(lags, fields, sign, period)
    load = torque(sign) / TORQUE
    result = []
    for row, i in enumerate(left):
        if i < 0:
            result.append(Point(STOPS[-i - 1]))
            continue
        a, b = fields[row, i : i + 2]
        u = (a[5] + load) / ((a[5] + load) - (b[5] + load))
        if not 0 <= u <= 1:
            raise ValueError("Escaped torque bracket")
        lag = lags[i] + u * (lags[i + 1] - lags[i])
        result.append(reading(lag, a + u * (b - a), sign))
    return result


def contact_subset(rotor, atoms):
    """Contact calls only use coordinates, species and each subset radius."""
    return replace(rotor, atoms=atoms, bonds=np.empty((0, 2), int))


def split_mesh(partition):
    common, bands = partition
    ref, _, driver = m.base()
    return (
        parts.Mesh(driver, contact_subset(ref.part, common)),
        tuple(
            tuple(parts.Mesh(driver, contact_subset(ref.part, group[k])) for k in m.MASKS)
            for group in bands
        ),
    )


def distant(group, poses):
    """Conservative radial bound using *every* alternative and lag in this pose."""
    beta = poses[:, 1, None]
    xy = np.vstack([q.follower.atoms.xyz[:, :2] for q in group])
    x, y = xy.T
    co, si = np.cos(beta), np.sin(beta)
    r2 = (x * co - y * si + poses[:, 2, None]) ** 2 + (x * si + y * co) ** 2
    return r2.min() > (group[0].driver.radius + 10.2 + 1e-8) ** 2


def components(meshes, turn, lags):
    shared, choices = meshes
    poses = coordinates(shared, turn, lags)
    fixed = shared.contacts(poses)
    patches = {}
    for i, group in enumerate(choices):
        if distant(group, poses):
            continue
        values = np.stack([option.contacts(poses) for option in group])
        # The kernel returns exactly 1000 in both separation columns
        # when it accumulates no interactions.
        if not (values[:, :, 7] == 1000).all():
            patches[i] = values
        elif (values[:, :, :6] != 0).any() or not (values[:, :, 6] == 1000).all():
            raise ValueError("Ambiguous empty interaction")
    if len(patches) > 5:
        raise ValueError("Nonlocal pose")
    return fixed, patches


def combine(fixed, patches, choices):
    assignments = np.asarray(choices)
    if (
        assignments.ndim != 2
        or assignments.shape[1] != len(patches)
        or not len(assignments)
        or assignments.dtype.kind not in "iu"
        or np.any(assignments < 0)
        or np.any(assignments >= len(m.MASKS))
    ):
        raise ValueError("Invalid local choice grid")
    total = np.broadcast_to(fixed, (len(assignments), *fixed.shape)).copy()
    for k, values in enumerate(patches.values()):
        patch = values[assignments[:, k]]
        total[:, :, :6] += patch[:, :, :6]
        total[:, :, 6:] = np.minimum(total[:, :, 6:], patch[:, :, 6:])
    return total


def factor(row):
    """Validate both signed entries per alternative. Keep exact integer losses."""
    if set(row) != {"index", "teeth", "ticks"} or len(row["ticks"]) != 2:
        raise ValueError("Wrong signs or columns")
    scores = []
    for pair in zip(*row["ticks"], strict=True):
        missed = lost = 0
        for x in pair:
            if type(x) is int:
                lost += x * x
            elif x in STOPS:
                missed += 1
            else:
                raise ValueError("Invalid measurement")
        scores.append((missed, lost))
    return ring.Factor(tuple(row["teeth"]), tuple(scores))


def one(meshes, idx):
    v = settings()
    lags = lag_grid()
    fixed, patches = components(meshes, idx / v["per_pitch"], lags)
    choices = np.array(list(product(ring.LETTERS, repeat=len(patches))), dtype=int)
    fields = combine(fixed, patches, choices)
    readings = [
        [q.entry() for q in interpolate(lags, fields, s, meshes[0].follower.period)] for s in SIGNS
    ]
    row = dict(index=idx, teeth=list(patches), ticks=readings)
    factor(row)
    return row


def sources():
    root = Path(parts.__file__).parent
    return {
        **{q.__name__: digest(Path(q.__file__)) for q in (m, m.f, m.c, mechanics, parts, ring)},
        **{name: digest(root / name) for name in ("contact.c", "contact_checked.c")},
        "loading": digest(Path(__file__)),
    }


def summarize(entries):
    v = settings()
    if len(entries) != v["full_turn_pitches"] * v["per_pitch"] or any(
        type(row["index"]) is not int or i != row["index"] or row["teeth"] != sorted(row["teeth"])
        for i, row in enumerate(entries)
    ):
        raise ValueError("Missing grid points or unordered sites")
    tables = [factor(row) for row in entries]
    return dict(
        version="tooth-loading-1",
        specification=PIN,
        inventory=v["inventory"],
        sources=sources(),
        signs=list(SIGNS),
        ticks_per_pN_nm=v["drive_ticks_per_pN_nm"],
        angles=len(tables),
        sizes={str(k): n for k, n in sorted(Counter(len(t.sites) for t in tables).items())},
        local_readings=2 * sum(len(t.costs) for t in tables),
        stops=dict(
            Counter(
                x for row in entries for column in row["ticks"] for x in column if type(x) is str
            )
        ),
        tables_sha256=hashlib.sha256(c.encode(entries)).hexdigest(),
    )


def record(summary, terms, entries, reserve):
    result = summarize(entries)
    raw = gzip.compress(c.encode(entries), compresslevel=9, mtime=0)
    m.f.budget(terms.parent, reserve, len(raw))
    if any(p.exists() or p.is_symlink() for p in (summary, terms)):
        raise ValueError("Require new files")
    with terms.open("xb") as f:
        f.write(raw)
    result["archive"] = digest(terms)
    with summary.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


def restore(summary=SUMMARY, terms=TERMS):
    report = m.s.read(summary)
    if terms.is_symlink() or digest(terms) != report["archive"]:
        raise ValueError("Different tooth contact archive")
    with gzip.open(terms) as src:
        data = src.read(8_000_001)
    entries = json.loads(data)
    if (
        len(data) > 8_000_000
        or c.encode(entries) != data
        or dict(summarize(entries), archive=digest(terms)) != report
    ):
        raise ValueError("Different contact tables or sources")
    return entries
