"""Cut repeated surface rows from hydrogen-terminated diamondoid gear teeth.

Every operation removes entire carbon sites with their attached hydrogens.
Each broken C–C bond gets one hydrogen on its retained side. All coordinates
and graph operations are deterministic, with no learned force field involved.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from nanollm.geometry import Atoms

from .parts import Rotor

LENGTH = 1.095
TYPES = (
    "flank-",
    "flank+",
    "tip-",
    "tip+",
    "diagonal-",
    "diagonal+",
    "upper-",
    "upper+",
    "lower-",
    "lower+",
)
PLAN = (
    (),
    *((x,) for x in TYPES),
    *itertools.combinations(TYPES, 2),
    ("tip-", "tip+", "diagonal-", "diagonal+"),
    ("upper-", "upper+", "lower-", "lower+"),
    ("flank-", "flank+", "tip-", "tip+"),
    ("flank-", "flank+", "upper-", "upper+", "lower-", "lower+"),
    tuple(TYPES),
)


def neighbors(rotor):
    edges = rotor.bonds
    atoms = rotor.atoms.numbers
    if (
        not np.isin(atoms, (1, 6)).all()
        or edges.ndim != 2
        or edges.shape[1] != 2
        or edges.min() < 0
        or edges.max() >= len(atoms)
        or not np.isfinite(rotor.atoms.xyz).all()
    ):
        raise ValueError("Requires an indexed C/H rotor")
    carbon = [set() for _ in atoms]
    hydrogen = [set() for _ in atoms]
    for left, right in edges:
        if left == right:
            raise ValueError("Self edge")
        (carbon if atoms[left] == 6 else hydrogen)[right].add(int(left))
        (carbon if atoms[right] == 6 else hydrogen)[left].add(int(right))
    counts = [len(a) + len(b) for a, b in zip(carbon, hydrogen, strict=True)]
    if (
        sum(counts) != 2 * len(edges)
        or np.any(np.array(counts)[atoms == 1] != 1)
        or (atoms[edges] == 1).all(axis=1).any()
    ):
        raise ValueError("Bad original bonds")
    return carbon, hydrogen


def paths(carbon, eligible, tooth):
    """Simple CH2–(CH)n–CH2 edge paths of five or eight carbons on one tooth."""
    for start in np.flatnonzero(eligible):
        if len(carbon[start]) != 2:
            continue
        stack = [(int(start),)]
        while stack:
            path = stack.pop()
            for j in sorted(carbon[path[-1]]):
                if not eligible[j] or j in path or tooth[start] != tooth[j]:
                    continue
                if len(carbon[j]) == 2 and len(path) in (4, 7) and j > start:
                    yield (*path, j)
                if len(carbon[j]) == 3 and len(path) < 7:
                    stack.append((*path, j))


def identify(rotor, carbon, hydrogen):
    p = rotor.atoms.xyz
    r = np.linalg.norm(p[:, :2], axis=1)
    angle = np.arctan2(p[:, 1], p[:, 0]) / rotor.period
    eligible = (rotor.atoms.numbers == 6) & (r > r.max() - 8)
    mean = np.angle(np.exp(2j * np.pi * angle[eligible]).mean()) / (2 * np.pi)
    tooth = np.rint(angle - mean).astype(int) % rotor.teeth
    phase = (angle - mean + 0.5) % 1 - 0.5
    families = {k: {} for k in TYPES}
    for path in paths(carbon, eligible, tooth):
        ids = np.array(path)
        idx = int(tooth[ids[0]])
        if any(len(carbon[i]) + len(hydrogen[i]) != 4 for i in ids):
            raise ValueError("Unexpected degree in surface row")
        delta = phase[ids]
        height = p[ids, 2]
        direction = delta.mean()
        if len(ids) == 5:
            kind = "upper" if height.mean() > 0 else "lower"
        elif r[ids].mean() < r.max() - 3:
            kind = "flank"
        else:
            # Two crossing paths can have indistinguishable polar centroids.
            kind = "tip"
            alternate = height - height.mean()
            covariance = delta @ alternate
            if abs(covariance) > 0.1:
                kind, direction = "diagonal", covariance
        name = kind + ("+" if direction > 0 else "-")
        if idx in families[name]:
            raise ValueError(f"Ambiguous {name} on {rotor.key} tooth {idx}")
        families[name][idx] = tuple(sorted(path))
    if any(len(d) != rotor.teeth for d in families.values()):
        raise ValueError(f"Missing recurring tooth row for {rotor.key}")
    return {name: tuple(d[i] for i in range(rotor.teeth)) for name, d in families.items()}


class Reject(ValueError):
    """A proposed union of otherwise allowed cuts breaks an invariant."""


@dataclass(frozen=True)
class Variant:
    part: Rotor
    recipe: tuple[str, ...]
    retained: np.ndarray
    caps: np.ndarray
    removed: np.ndarray
    checks: dict

    def fixed(self, before):
        if len(before) != len(self.retained) + len(self.removed) or before[self.removed].any():
            raise ValueError("A cut touched a mounting site")
        return np.r_[before[self.retained], np.zeros(len(self.caps), dtype=bool)]

    def manifest(self):
        return dict(
            recipe=list(self.recipe),
            source=self.part.origin,
            atoms=len(self.part.atoms),
            bonds=len(self.part.bonds),
            inertia_amu_a2=self.part.inertia,
            radius_angstrom=self.part.radius,
            deleted_sites=len(self.removed),
            hydrogen_caps=len(self.caps),
            **self.checks,
        )


def centered(atoms):
    weight = np.where(atoms.numbers == 1, 1.008, 12.011)
    center = np.average(atoms.xyz, axis=0, weights=weight)
    return float(weight.sum()), center


def check_caps(atoms, start, parent):
    # Every new hydrogen must see only its intended carbon at covalent distance.
    pos, z = atoms.xyz, atoms.numbers
    x = pos[start:]
    carbons = np.flatnonzero(z == 6)
    dc, idx = cKDTree(pos[carbons]).query(x, k=2)
    dh = cKDTree(pos[z == 1]).query(x, k=2)[0][:, 1]
    if (
        not np.array_equal(carbons[idx[:, 0]], parent)
        or not np.allclose(dc[:, 0], LENGTH, rtol=0.0, atol=1e-8)
        or dh.min() < 1.57
        or dc[:, 1].min() < 1.8
    ):
        raise Reject("New hydrogen contact")
    return dict(min_new_hh=float(dh.min()), min_new_nonbond_hc=float(dc[:, 1].min()))


def cut(rotor, graph, rows, recipe):
    carbon, hydrogen = graph
    z, xyz = rotor.atoms.numbers, rotor.atoms.xyz
    if len(recipe) != len(set(recipe)) or set(recipe) - set(TYPES):
        raise ValueError("Unknown or repeated program")
    if not recipe:
        return Variant(
            rotor,
            (),
            np.arange(len(z)),
            np.empty((0, 2), dtype=int),
            np.array([], dtype=int),
            dict(mass_da=centered(rotor.atoms)[0], deleted_carbons=0, center_change_angstrom=0.0),
        )
    by_tooth = [{i for kind in recipe for i in rows[kind][tooth]} for tooth in range(rotor.teeth)]
    erase = set().union(*by_tooth)
    if len(erase) != len(by_tooth[0]) * rotor.teeth or any(
        len(row) != len(by_tooth[0]) for row in by_tooth
    ):
        raise Reject("Asymmetric carbon edit")
    removed = np.array(sorted(erase.union(*(hydrogen[i] for i in erase))), dtype=int)
    pairs = sorted((keep, i) for i in erase for keep in carbon[i] - erase)
    # Two caps aimed at one removed site would collide. Reject before placing either.
    if not pairs or len({i for _, i in pairs}) != len(pairs):
        raise Reject("Converging cap directions")
    for keep, _ in pairs:
        if (
            len(carbon[keep]) - len(carbon[keep] & erase) < 2
            or len(carbon[keep]) + len(hydrogen[keep]) != 4
        ):
            raise Reject("Undercoordinated core or flexible terminal carbon")
    retained = np.setdiff1d(np.arange(len(z)), removed, assume_unique=True)
    remap = np.full(len(z), -1, int)
    remap[retained] = np.arange(len(retained))
    caps = np.asarray(pairs)
    a, b = caps.T
    direction = xyz[b] - xyz[a]
    cap_xyz = xyz[a] + LENGTH * direction / np.linalg.norm(direction, axis=1)[:, None]
    atoms = Atoms(
        np.r_[z[retained], np.ones(len(pairs), dtype=z.dtype)], np.vstack([xyz[retained], cap_xyz])
    )
    checks = check_caps(atoms, len(retained), remap[a])
    edges = remap[rotor.bonds]
    edges = np.concatenate(
        [
            edges[(edges >= 0).all(axis=1)],
            np.column_stack([remap[a], np.arange(len(retained), len(atoms))]),
        ]
    )
    degree = np.bincount(edges.flatten(), minlength=len(atoms))
    old_degree = np.bincount(rotor.bonds.flatten(), minlength=len(z))
    if not np.array_equal(degree[: len(retained)], old_degree[retained]) or not np.all(
        degree[len(retained) :] == 1
    ):
        raise Reject("Changed valence")
    adj = coo_matrix((np.ones(len(edges)), edges.T), shape=(len(atoms), len(atoms)))
    if connected_components(adj, directed=False, return_labels=False) != 1:
        raise Reject("Rotor disconnected")
    mass, center = centered(atoms)
    _, original = centered(rotor.atoms)
    drift = float(np.linalg.norm((center - original)[:2]))
    if drift > 0.05:
        raise Reject("Lateral imbalance")
    checks.update(mass_da=mass, deleted_carbons=len(erase), center_change_angstrom=drift)
    name = rotor.key + "." + ".".join(recipe)
    part = Rotor(name, rotor.teeth, atoms, edges, rotor.origin)
    return Variant(part, recipe, retained, caps, removed, checks)


def catalog(rotor):
    graph = neighbors(rotor)
    rows = identify(rotor, *graph)
    accepted, rejected, seen = {}, {}, set()
    for code, program in enumerate(PLAN):
        try:
            variant = cut(rotor, graph, rows, program)
            signature = variant.removed.tobytes()
            if signature in seen:
                raise Reject("Equivalent program")
        except Reject as err:
            rejected[code] = str(err)
            continue
        accepted[code] = variant
        seen.add(signature)
    return accepted, rejected
