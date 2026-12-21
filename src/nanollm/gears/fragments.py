"""Extract neutral, hydrogen-terminated fragments for local force checks."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.spatial.distance import pdist

# Source order of the intact S8 followed by S16. H, rim parent, nearby bushing C.
CONTACTS = {"h15558": (15558, 5632, 5373), "h15703": (15703, 5637, 4606)}
LENGTH = 1.095


def neighbors(z, bonds):
    graph = [set() for _ in z]
    for i, j in bonds:
        if i == j or j in graph[i]:
            raise ValueError("Duplicate or self edge")
        graph[i].add(int(j))
        graph[j].add(int(i))
    if any(z[i] == 1 and len(a) != 1 for i, a in enumerate(graph)):
        raise ValueError("Hydrogen has unexpected degree")
    return graph, [{j for j in a if z[j] == 6} for a in graph]


def closure(nodes, graph):
    """Include shared external carbon neighbors before adding caps."""
    region = set(nodes)
    while True:
        outside = set().union(*(graph[i] for i in region)) - region
        add = {i for i in outside if len(graph[i] & region) > 1}
        if not add:
            return region
        region.update(add)


def matching(remaining, graph):
    """A possible pairing of trivalent sites is a valence screen, not a bond assignment."""
    if not remaining:
        return []
    if len(remaining) % 2:
        return None
    left = min(remaining, key=lambda i: (len(graph[i] & remaining), i))
    for right in sorted(graph[left] & remaining):
        rest = matching(remaining - {left, right}, graph)
        if rest is not None:
            return [[left, right], *rest]
    return None


def region(z, graph, carbon, center, shell):
    h, parent, near = center
    if graph[h] != {parent} or tuple(z[list(center)]) != (1, 6, 6) or not 1 <= shell <= 3:
        raise ValueError("Unexpected contact or shell")
    core = {parent, near}
    for _ in range(shell):
        core.update(set().union(*(carbon[i] for i in core)))
    core = closure(core, carbon)
    outside = sorted(set().union(*(carbon[j] for j in core)) - core)
    for n in range(4):
        options = []
        for added in combinations(outside, n):
            atoms = closure(core | set(added), carbon)
            if any(len(graph[i]) not in (3, 4) for i in atoms):
                continue
            pairs = matching({i for i in atoms if len(graph[i]) == 3}, carbon)
            if pairs is not None:
                options.append((len(atoms), sorted(atoms), pairs))
        if options:
            _, sites, pairs = min(options)
            return set(sites), pairs
    raise ValueError("Could not find a neutral fragment with a trivalent matching")


def topology(z, bonds, name, shell):
    graph, carbon = neighbors(z, bonds)
    center = CONTACTS[name]
    core, pairs = region(z, graph, carbon, center, shell)
    keep = sorted(core | {j for i in core for j in graph[i] if z[j] == 1})
    cuts = sorted([i, j] for i in core for j in carbon[i] if j not in core)
    idx = {v: k for k, v in enumerate(keep)}
    edges = sorted([idx[i], idx[j]] for i in keep for j in graph[i] if j in idx and i < j)
    edges.extend([idx[i], len(keep) + n] for n, (i, _) in enumerate(cuts))
    numbers = np.r_[z[keep], np.ones(len(cuts), dtype=int)]
    new, _ = neighbors(numbers, edges)
    if (
        numbers.sum() % 2
        or len({j for _, j in cuts}) != len(cuts)
        or any(len(new[i]) != len(graph[v]) for i, v in enumerate(keep))
    ):
        raise ValueError("Invalid frontier")
    return dict(
        contact=name,
        shell=shell,
        source=keep,
        caps=cuts,
        edges=edges,
        numbers=numbers.tolist(),
        trivalent_matching=pairs,
        center=list(map(idx.get, center)),
        formula=f"C{len(core)}H{len(numbers) - len(core)}",
        cap_length_angstrom=LENGTH,
    )


def coords(t, x):
    left, right = np.asarray(t["caps"]).T
    delta = x[right] - x[left]
    caps = x[left] + delta * (t["cap_length_angstrom"] / np.linalg.norm(delta, axis=1)[:, None])
    xyz = np.vstack((x[t["source"]], caps))
    tags = np.asarray(t["numbers"])
    i, j = np.triu_indices(len(tags), 1)
    sums = tags[i] + tags[j]
    distances = pdist(xyz)
    # Only the deliberately retained short native contact may be strongly compressed.
    new = j >= len(t["source"])
    linked = {tuple(sorted(edge)) for edge in t["edges"]}
    selected = np.array([(a, b) not in linked for a, b in zip(i, j, strict=True)])
    close = selected & new & (distances < np.where(sums == 2, 1.35, 1.60))
    if np.any(close) or distances.min() < 0.8 or not np.isfinite(xyz).all():
        raise ValueError("Cap overlap")
    return xyz


def outward(x, t):
    h, _, near = t["center"]
    v = x[h] - x[near]
    return v / np.linalg.norm(v)
