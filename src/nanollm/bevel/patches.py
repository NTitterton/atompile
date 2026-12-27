"""Neutral, closed carbon fragments for a boundary study on a cold control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atompile.fetch import atomic_json, digest
from nanollm.gears import fragments

from . import forcecheck as fc
from . import geometry, relaxed


def boundary(sites, depth):
    b = geometry.assembly()
    neighbors, carbon = fragments.neighbors(b.numbers, b.bonds)
    inside = set(sites)
    if not 1 <= depth <= 6 or not inside or any(b.numbers[i] != 6 for i in inside):
        raise ValueError("Expected seed carbons and a shell count from 1 to 6")
    for _ in range(depth):
        inside.update(set().union(*(carbon[i] for i in inside)))
    inside = fragments.closure(inside, carbon)
    if any(len(neighbors[i]) != 4 for i in inside):
        raise ValueError("Need a saturated piece")
    cuts = sorted([i, j] for i in inside for j in carbon[i] if j not in inside)
    keep = sorted(inside | {j for i in inside for j in neighbors[i] if b.numbers[j] == 1})
    index = {j: i for i, j in enumerate(keep)}
    links = sorted([index[i], index[j]] for i in keep for j in neighbors[i] if j in index and i < j)
    links.extend([index[i], len(keep) + k] for k, (i, _) in enumerate(cuts))
    numbers = b.numbers[keep].astype(int).tolist() + [1] * len(cuts)
    graph, _ = fragments.neighbors(np.asarray(numbers), links)
    if (
        not cuts
        or len({j for i, j in cuts}) != len(cuts)
        or any(len(graph[i]) != (1 if z == 1 else 4) for i, z in enumerate(numbers))
    ):
        raise ValueError("Repeated or missing termination")
    return dict(
        source=keep, caps=cuts, numbers=numbers, edges=links, cap_length_angstrom=fragments.LENGTH
    )


def patch(cfg, name, depth, x):
    spec = cfg[name]
    t = boundary(spec["seeds"], depth)
    if cfg["cap_length_angstrom"] != t["cap_length_angstrom"]:
        raise ValueError("Different cap length")
    v = fragments.coords(t, x)
    i, j = spec["axis"]
    z = geometry.assembly().numbers
    side = fc.output()
    if not side[j] or any(p not in t["source"] for p in (i, j)):
        raise ValueError("Incomplete central sites")
    axis = x[j] - x[i]
    gap = float(np.linalg.norm(axis))
    axis /= gap
    if name == "tooth":
        b = geometry.assembly()
        first, second = (np.flatnonzero(b.chunks == k) for k in (2, 3))
        d, k = cKDTree(x[second]).query(x[first])
        a = d.argmin()
        if (
            [first[a], second[k[a]]] != spec["axis"]
            or z[i] != 1
            or z[j] != 1
            or not all(z[q] == 6 for q in spec["seeds"])
        ):
            raise ValueError("Different closest contact")
        shift = np.flatnonzero(side[t["source"] + [p for p, _ in t["caps"]]]).tolist()
    elif name == "core":
        if z[j] != 6 or z[i] != 6 or np.linalg.norm(x - x[j], axis=1).argsort()[1] != i:
            raise ValueError("Different carbon environment")
        shift = [t["source"].index(j)]
    else:
        raise ValueError("Unknown patch")
    if sum(t["numbers"][k] for k in shift) % 2 and name == "tooth":
        raise ValueError("Odd number of electrons on output fragment")
    dist = np.linalg.norm(v[len(t["source"]) :] - x[j], axis=1)
    return dict(
        name=name,
        depth=depth,
        topology=t,
        coordinates_angstrom=v.tolist(),
        axis=axis.tolist(),
        distance_angstrom=gap,
        move=shift,
        closest_cap_angstrom=float(dist.min()),
    )


def inputs(cfg, directory, data, pin):
    if cfg["source"] != data.sha256:
        raise ValueError("Different Bevel Flex source")
    r = next(r for r in relaxed.frames(data, offset=1144) if r.info["state_id"] == cfg["state"])
    if r.info["stage"] != "cold" or r.info["array_sha256"] != cfg["sha256"]:
        raise ValueError("Different calibration state")
    files = {}
    for depth in cfg["shells"]:
        for name in ("tooth", "core"):
            doc = patch(cfg, name, depth, r.positions)
            key = f"{name}-{depth}"
            path = directory / (key + ".json")
            atomic_json(path, doc)
            files[key] = digest(path)
            print(key, len(doc["topology"]["numbers"]), doc["closest_cap_angstrom"], flush=True)
    proof = dict(
        protocol=pin,
        source=r.info,
        files=files,
        code={
            p.name: digest(p) for p in (Path(__file__), Path(fragments.__file__), Path(fc.__file__))
        },
    )
    atomic_json(directory / "index.json", proof)
