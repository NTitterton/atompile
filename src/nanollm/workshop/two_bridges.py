"""Carbon graphs for isolated edits and pairs. Full programs can be rebuilt separately."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from atompile import two_bridges as rules

from . import restored_paths as model


def carbon(body, removed):
    keep = body.z == 6
    keep[removed] = False
    ix = np.flatnonzero(keep)
    pos = np.full(len(keep), -1, np.int64)
    pos[ix] = np.arange(len(ix))
    edges = pos[body.base.bonds]
    bonds = edges[(edges >= 0).all(axis=1)]
    return SimpleNamespace(atoms=SimpleNamespace(xyz=body.xyz[ix], numbers=body.z[ix]), bonds=bonds)


def is_path(sites, adj):
    """The stored site numbers need not be in chain order."""
    left = set(sites)
    n = len(sites)
    if not 2 <= n <= 10 or len(left) != n:
        return False
    degrees = sorted(len(left.intersection(adj[i])) for i in sites)
    if degrees != [1, 1] + [2] * (n - 2):
        return False
    stack = [left.pop()]
    while stack:
        seen = left.intersection(adj[stack.pop()])
        left.difference_update(seen)
        stack.extend(seen)
    return not left


@lru_cache(maxsize=1)
def bank():
    rules.config()
    f, old, driver, body = model.inputs()
    skip = rules.forbidden(f)
    x = carbon(body, old)
    chains = [tuple(v[1]) for v in f["chains"]]
    adj = model.p.graph()
    blocked = set()
    for i, a in enumerate(chains):
        neighborhood = set(a).union(*(adj[z] for z in a))
        blocked.update(
            (i, j) for j in range(i + 1, len(chains)) if not neighborhood.isdisjoint(chains[j])
        )
    if (
        skip != blocked
        or model.original.stiffness(x) != f["k_A2"]
        or not all(is_path(a, adj) for a in chains)
    ):
        raise ValueError("Different parent graph, paths or stiffness")
    return f, old, driver, body, x, frozenset(rules.experiments(f))


def measure(key, *, reverse=False):
    """Compare the bare graph with a saturated drawing when one can be constructed."""
    f, old, _, body, base, allowed = bank()
    if not isinstance(key, tuple) or key not in allowed or any(type(j) is not int for j in key):
        raise ValueError("Only registered individual and two-path terms")
    edited = rules.edit(f, old, key)
    graph = carbon(body, edited)
    geometry = "eligible"
    check = graph
    try:
        capped = body.build(edited)
    except model.p.c.Rejected as exc:
        geometry = str(exc)
        if geometry not in rules.rf.REJECTED:
            raise
    else:
        if not np.array_equal(
            capped.part.atoms.xyz[capped.part.atoms.numbers == 6], graph.atoms.xyz
        ):
            raise ValueError("Changed carbon positions")
        if reverse:
            check = capped.part
    row = dict(
        ids=list(key),
        sites=model.cut.edge.stamp(edited),
        geometry=geometry,
        k_A2=model.original.stiffness(check),
        net_atoms=len(graph.atoms.xyz) - len(base.atoms.xyz),
        net_bonds=len(graph.bonds) - len(base.bonds),
    )
    rules.validate(row, key)
    return row


def drawing(level, paths):
    """Geometry only. Screening this candidate does not solve its stiffness."""
    f, old, driver, body, _, _ = bank()
    key = rules.ids(f, level, paths)
    changed = rules.edit(f, old, key)
    x = body.build(changed)
    formula = tuple(
        a - b for a, b in zip(f["composition"], model.p.composition(x.part), strict=True)
    )
    if (
        formula != (level, 8, 2 * level - 4)
        or model.p.c.mass(driver.atoms) + model.p.c.mass(x.part.atoms) != rules.MASSES[level]
        or model.cut.edge.stamp(changed) != model.p.c.stamp(changed)
    ):
        raise ValueError("Wrong composition or geometry")
    return x, changed
