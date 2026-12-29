"""Change material inside a finished H16 gear while protecting the shaft and teeth.

This is a geometry search. The scalar carbon graph proxy is not a force model.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve

from nanollm.gears import carve, joint, parts, turn_live
from nanollm.geometry import Atoms

from . import tooth_rows

SEED = 240317
BUDGET = 90
MAX_DRIFT = 0.05


def mass(atoms):
    """Millidaltons, including all terminal hydrogens."""
    z = atoms.numbers
    if z.ndim != 1 or not z.size or not np.isin(z, (1, 6)).all():
        raise ValueError("Expected C and H")
    return int(np.where(z == 1, 1008, 12011).sum())


def radii(xyz):
    return np.hypot(xyz[:, 0], xyz[:, 1])


@dataclass(frozen=True, slots=True)
class Slot:
    # Angular position in thousandths of a degree, distances and semiaxes
    # in hundredths of an angstrom, local orientation in degrees.
    angle: int
    distance: int
    along: int
    across: int
    tilt: int

    def __post_init__(self):
        bounds = ((0, 359999), (1500, 2700), (300, 1150), (300, 1150), (-90, 90))
        if any(
            type(k) is not int or not lo <= k <= hi
            for k, (lo, hi) in zip(self.code(), bounds, strict=True)
        ):
            raise ValueError("Invalid ellipse")

    def code(self):
        return [self.angle, self.distance, self.along, self.across, self.tilt]

    def contains(self, x, y):
        angle = math.radians(self.angle / 1000)
        c, s = math.cos(angle), math.sin(angle)
        a = c * x + s * y - self.distance / 100
        b = -s * x + c * y
        t = math.radians(self.tilt)
        u, v = math.cos(t), math.sin(t)
        return (
            np.square((u * a + v * b) / (self.along / 100))
            + np.square((-v * a + u * b) / (self.across / 100))
            < 1
        )


class Rejected(ValueError):
    pass


class Body:
    def __init__(self, base):
        self.base = base
        atoms = base.atoms
        self.z, self.xyz = atoms.numbers, atoms.xyz
        self.r = radii(self.xyz)
        self.allowed = (self.z == 6) & (self.r > 12) & (self.r < 30)
        self.sites = np.flatnonzero(self.allowed)
        self.degree = np.bincount(base.bonds.ravel(), minlength=len(self.z))
        if not np.array_equal(self.degree, np.where(self.z == 1, 1, 4)):
            raise ValueError("Expected saturated H16 drawing")
        carve.neighbors(base)
        a, b = base.bonds.T
        both = (self.z[a] == 6) & (self.z[b] == 6)
        self.u, self.v = np.concatenate([base.bonds[both], base.bonds[both, ::-1]]).T
        # Point every X-H edge from carbon to hydrogen.
        cc = self.z[a] == 6
        self.parent = np.where(cc, a, b)[~both]
        self.child = np.where(cc, b, a)[~both]
        self.center = carve.centered(atoms)[1]

    def project(self, slots):
        """Convert a program to deleted carbons. Reject cycles at the bond boundary."""
        if not 1 <= len(slots) <= 12 or not all(isinstance(s, Slot) for s in slots):
            raise ValueError("Expected one to twelve ellipses")
        x, y = self.xyz[self.sites, :2].T
        erased = np.zeros(len(self.z), dtype=bool)
        erased[self.sites] = np.logical_or.reduce([s.contains(x, y) for s in slots])
        seen = set()
        for _ in range(64):
            packed = np.packbits(erased).tobytes()
            if packed in seen:
                raise Rejected("boundary cycle")
            seen.add(packed)
            # A kept carbon needs two carbon neighbors, and at most one
            # retained atom can aim a new cap at a given deleted site.
            kept = np.bincount(self.u[~erased[self.v]], minlength=len(erased))
            weak = (~erased) & (self.z == 6) & (kept < 2)
            if np.any(weak):
                if (weak & self.allowed).any():
                    erased[weak & self.allowed] = True
                else:
                    erased[self.v[weak[self.u]]] = False
                continue
            restore = erased & (kept >= 2)
            if not restore.any():
                if not erased.any():
                    raise Rejected("empty")
                return np.flatnonzero(erased)
            erased[restore] = False
        raise Rejected("boundary limit")

    def build(self, removed):
        ids = np.asarray(removed)
        n = len(self.z)
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= n
            or not (ids[1:] > ids[:-1]).all()
            or not self.allowed[ids].all()
        ):
            raise ValueError("Expected sorted unique interior carbons")
        erased = np.zeros(n, dtype=bool)
        erased[ids] = True
        erased[self.child] = erased[self.parent]
        cut = (~erased[self.u]) & erased[self.v]
        a, b = self.u[cut], self.v[cut]
        if not len(a) or len(np.unique(b)) != len(b):
            raise Rejected("converging caps")
        kept = np.bincount(self.u[~erased[self.v]], minlength=n)
        if np.any((~erased) & (self.z == 6) & (kept < 2)):
            raise Rejected("terminal carbon")
        order = np.lexsort((b, a))
        a, b = a[order], b[order]
        retained = np.flatnonzero(~erased)
        old = len(retained)
        remap = np.full(n, -1, int)
        remap[retained] = np.arange(old)
        vec = self.xyz[b] - self.xyz[a]
        caps = self.xyz[a] + carve.LENGTH * vec / np.linalg.norm(vec, axis=1)[:, None]
        changed = np.concatenate([self.r[erased], radii(caps)])
        if changed.min() <= 10 or changed.max() >= 32:
            raise Rejected("protected site")
        atoms = Atoms(
            np.r_[self.z[retained], np.ones(len(a), self.z.dtype)],
            np.vstack([self.xyz[retained], caps]),
        )
        _, center = carve.centered(atoms)
        drift = float(np.linalg.norm((center - self.center)[:2]))
        if drift > MAX_DRIFT:
            raise Rejected("imbalance")
        try:
            checks = carve.check_caps(atoms, old, remap[a])
        except carve.Reject as ex:
            raise Rejected("cap clearance") from ex
        bonds = remap[self.base.bonds]
        bonds = np.vstack(
            [bonds[(bonds >= 0).all(1)], np.column_stack([remap[a], np.arange(old, len(atoms))])]
        )
        degree = np.bincount(bonds.ravel(), minlength=len(atoms))
        if not np.array_equal(degree, np.where(atoms.numbers == 6, 4, 1)):
            raise Rejected("changed valence")
        adj = sparse.coo_matrix((np.ones(len(bonds)), bonds.T), shape=(len(atoms),) * 2)
        if csgraph.connected_components(adj, directed=False, return_labels=False) != 1:
            raise Rejected("disconnected")
        checks.update(
            mass_da=mass(atoms) / 1000,
            deleted_carbons=len(ids),
            center_change_angstrom=drift,
            center_offset_angstrom=float(np.linalg.norm(center[:2])),
            smallest_edit_radius_A=float(changed.min()),
            largest_edit_radius_A=float(changed.max()),
        )
        key = stamp(ids)
        part = parts.Rotor("H16.body." + key[:12], 16, atoms, bonds, self.base.origin)
        return carve.Variant(
            part, ("body",), retained, np.column_stack((a, b)), np.flatnonzero(erased), checks
        )


def stamp(ids):
    return hashlib.sha256(np.array(ids, dtype="<i8").tobytes()).hexdigest()


@lru_cache(maxsize=1)
def stock():
    return joint.parts_bank()[0][0].part, Body(tooth_rows.variant("H16", 963).part)


def graph_score(xyz, z, bonds, *, flow=False):
    """Unit edges between carbons, inner value 1, outer value 0. Solve on the rest."""
    indices = np.flatnonzero(z == 6)
    a, b = bonds.T
    carbons = (z[a] == 6) & (z[b] == 6)
    u, v = a[carbons], b[carbons]
    links = sparse.coo_matrix(
        (np.ones(len(u), dtype=np.int32), (u, v)), shape=(len(z), len(z))
    ).tocsr()
    links = (links + links.T)[indices, :][:, indices].tocsr()
    r = radii(xyz[indices])
    inner = r <= 10
    outer = r >= 40
    free = ~(inner | outer)
    if (
        not (inner.any() and outer.any() and free.any())
        or csgraph.connected_components(links, directed=False, return_labels=False) != 1
    ):
        raise ValueError("Need a connected hub and rim")
    lap = csgraph.laplacian(links).tocsc()
    potentials = inner.astype(float)
    potentials[free] = spsolve(
        lap[free, :][:, free],
        -(lap @ potentials)[free],
        permc_spec="MMD_AT_PLUS_A",
        use_umfpack=False,
    )
    currents = lap @ potentials
    total = float(currents[inner].sum())
    if (
        not total > 0
        or np.max(np.abs(currents[free])) > 1e-9
        or abs(total + currents[outer].sum()) > 1e-8
    ):
        raise ValueError("Unbalanced graph solve")
    stats = dict(conductance=round(total, 9))
    if flow:
        # With unit edge capacities, flow counts edge-disjoint carbon paths.
        n = len(r)
        arcs = links.tocoo()
        p, q = np.flatnonzero(inner), np.flatnonzero(outer)
        capacity = int(links.nnz) + 1
        graph = sparse.coo_matrix(
            (
                np.r_[arcs.data, np.full(len(p) + len(q), capacity, dtype=np.int32)],
                (
                    np.r_[arcs.row, np.full(len(p), n), q],
                    np.r_[arcs.col, p, np.full(len(q), n + 1)],
                ),
            ),
            shape=(n + 2, n + 2),
        )
        stats["edge_disjoint_paths"] = int(csgraph.maximum_flow(graph.tocsr(), n, n + 1).flow_value)
    return stats


def measure(part, flow=True):
    return graph_score(part.atoms.xyz, part.atoms.numbers, part.bonds, flow=flow)


def circles():
    for count in (6, 7, 8, 9):
        for k in range(16):
            for width in (540, 580, 620, 660, 700, 740, 780, 820):
                yield tuple(
                    Slot(round(360000 * (i + k / 16) / count), 2100, width, width, 0)
                    for i in range(count)
                )


def mutate(slots, rng):
    """Vary an opening and, for even counts, its opposite to help retain balance."""
    index = rng.randrange(len(slots))
    pair = (index + len(slots) // 2) % len(slots) if len(slots) % 2 == 0 else index
    shift = rng.randint(-4500, 4500)
    changes = [
        rng.randint(-105, 105),
        rng.randint(-120, 120),
        rng.randint(-120, 120),
        rng.randint(-25, 25),
    ]
    out = list(slots)
    for i in sorted({index, pair}):
        before = slots[i]
        vals = [(before.angle + shift) % 360000]
        for x, d, (lo, hi) in zip(
            before.code()[1:],
            changes,
            ((1500, 2700), (300, 1150), (300, 1150), (-90, 90)),
            strict=True,
        ):
            vals.append(min(hi, max(lo, x + d)))
        out[i] = Slot(*vals)
    return tuple(out)


def mutate_ring(slots, rng):
    """Keep identical circular openings at equal angular spacing."""
    n = len(slots)
    offset = (slots[0].angle + rng.randint(-4500, 4500)) % (360000 // n)
    d = min(2700, max(1500, slots[0].distance + rng.randint(-105, 105)))
    w = min(1150, max(300, slots[0].along + rng.randint(-120, 120)))
    return tuple(Slot(round(360000 * i / n + offset) % 360000, d, w, w, 0) for i in range(n))


def eligible(total, baseline):
    return 100 * total <= BUDGET * baseline


def describe(left, right):
    return dict(
        atoms=len(right.atoms),
        bonds=len(right.bonds),
        mass_mDa=mass(right.atoms),
        pair_mDa=mass(left.atoms) + mass(right.atoms),
        moment_Da_A2=round(right.inertia, 5),
        **measure(right),
    )


def generation():
    driver, body = stock()
    reference = describe(driver, body.base)
    budget = reference["pair_mDa"]
    keepers = []
    seen = set()
    trace = []

    def evaluate(i, slots, parent):
        info = dict(id=i, parent=parent, slots=[slot.code() for slot in slots])
        trace.append(info)
        try:
            ids = body.project(slots)
            key = stamp(ids)
            info["carbon_sha256"] = key
            if key in seen:
                raise Rejected("duplicate")
            seen.add(key)
            cut = body.build(ids)
            total = mass(driver.atoms) + mass(cut.part.atoms)
            info["pair_mDa"] = total
            if not eligible(total, budget):
                raise Rejected("over mass")
            score = measure(cut.part, False)["conductance"]
        except Rejected as err:
            info["result"] = str(err)
        else:
            info.update(result="eligible", conductance=score)
            keepers.append((-score, total, i, slots))
            keepers.sort()

    def winner():
        _, _, i, slots = keepers[0]
        ids = body.project(slots)
        cut = body.build(ids)
        check = {k: round(v, 8) if type(v) is float else v for k, v in cut.checks.items()}
        return dict(
            trace[i],
            **describe(driver, cut.part),
            checks=check,
            removed_sites=len(cut.removed),
            new_caps=len(cut.caps),
        )

    def counts(start):
        return dict(sorted(Counter(row["result"] for row in trace[start:]).items()))

    for i, slots in enumerate(circles()):
        evaluate(i, slots, None)
    if not keepers:
        raise ValueError("No circular design under cap")
    first = winner()
    size = len(trace)
    stage1 = counts(0)
    initial_seen = seen.copy()
    initial_keepers = keepers.copy()

    def branch(mutation):
        rng = random.Random(SEED)
        start = len(trace)
        for i in range(start, start + size):
            _, _, parent, slots = rng.choice(keepers[:12])
            evaluate(i, mutation(slots, rng), parent)
        top = winner()
        history = list(leaders(trace[:size] + trace[start:]))
        steps = [
            {k: row[k] for k in ("id", "parent", "pair_mDa", "conductance")}
            for row in history
            if row["id"] >= start
        ]
        return top, counts(start), steps

    final, updates, improvements = branch(mutate)
    seen, keepers = initial_seen, initial_keepers
    ring, restricted, second = branch(mutate_ring)
    raw = hashlib.sha256(encode(trace)).hexdigest()
    return dict(
        version="body-cuts-v1",
        driver="S8",
        follower="H16",
        mask=963,
        seeds={k: turn_live.CAD[k] for k in joint.KEYS},
        percentage_cap=BUDGET,
        reference=reference,
        seed=SEED,
        starts=size,
        mutations=size,
        history_sha256=raw,
        grid=stage1,
        updates=updates,
        restricted=restricted,
        circular=first,
        ring=ring,
        selected=final,
        improvements=improvements,
        ring_improvements=second,
    ), trace


def encode(history):
    import json

    return json.dumps(history, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def leaders(trace):
    best = None
    for r in trace:
        if r["result"] != "eligible":
            continue
        k = (-r["conductance"], r["pair_mDa"], r["id"])
        if best is None or k < best:
            best = k
            yield r


def recover(report, name):
    """Reconstruct a named gear from the published ellipse program and verify it."""
    driver, body = stock()
    if report["reference"] != describe(driver, body.base) or report["percentage_cap"] != BUDGET:
        raise ValueError("Wrong stock or mass cap")
    if name == "reference":
        return driver, body.base
    if name not in ("circular", "ring", "selected"):
        raise ValueError("Unknown machine")
    row = report[name]
    slots = [Slot(*data) for data in row["slots"]]
    ids = body.project(slots)
    cut = body.build(ids)
    expected = describe(driver, cut.part)
    if (
        row["carbon_sha256"] != stamp(ids)
        or not eligible(expected["pair_mDa"], report["reference"]["pair_mDa"])
        or any(row[k] != v for k, v in expected.items())
        or row["checks"]
        != {k: round(v, 8) if type(v) is float else v for k, v in cut.checks.items()}
        or row["new_caps"] != len(cut.caps)
        or row["removed_sites"] != len(cut.removed)
    ):
        raise ValueError("Different rotor")
    return driver, cut.part
