"""Rank simultaneous cuts at a strictly fixed mass for each competition."""

from __future__ import annotations

import math
from collections import Counter
from itertools import combinations

import numpy as np

from . import bounded_chains as policies
from . import edge_trimming as edge
from . import service_loads as service

PIN = "c36b3c9dabfce339ebb2cbfa8ddba1ae129d7ef34b2821ace8f42029cf59653e"
START = "both-34-042"
MASS = 122_294_479
TORQUE = 1070
MODEL = "33c331d38c7204455dfdb9337eadd09e14124f0774b694b4deb19ef708a20c88"
GROUPS = {
    "one": (1, 8, 11, 11, 122_196_375),
    "two": (2, 16, 55, 55, 122_098_271),
    "three": (3, 24, 165, 165, 122_000_167),
    "four": (4, 24, 282, 222, 121_998_151),
}
PLAYERS = ("league", "supervised", "direct", "base", "prior", "unrounded", "springs")
SCALE = 100_000_000
COUNT = 20


def validate(cfg):
    if (
        cfg["version"] != "four-cuts-1"
        or cfg["parent"] != START
        or cfg["primary_group"] != "four"
        or cfg["primary_policy"] != "league"
        or cfg["designs"] != [[name, *spec] for name, spec in GROUPS.items()]
        or cfg["torque_pN_nm"] != TORQUE
        or cfg["parent_mDa"] != MASS
        or cfg["max_mDa_exclusive"] != 122_000_000
        or cfg["starting_chains"] != COUNT
        or tuple(cfg["agents"]) != PLAYERS
        or tuple(cfg["seeds"]) != policies.SEEDS
        or cfg["adapter_manifest"] != MODEL
        or cfg["attempts"] != 1
        or cfg["repeats"] != 1
        or cfg["ranking_scale"] != SCALE
    ):
        raise ValueError("Changed mass or selection rules")


def conflicts(paths, adj):
    """Exclude both simultaneous use of one site and bonds between distinct paths."""
    if list(paths) != sorted(set(paths)):
        raise ValueError("Expected distinct ordered chains")
    return [
        [i, j]
        for (i, x), (j, y) in combinations(enumerate(paths), 2)
        if not set(x).isdisjoint(y) or any(not set(adj[k]).isdisjoint(y) for k in x)
    ]


def choices(paths, exclusions, group):
    count, size, before, after, mass = GROUPS[group]
    blocked = {tuple(e) for e in exclusions}
    candidates = [
        ii
        for ii in combinations(range(len(paths)), count)
        if sum(len(paths[i]) for i in ii) == size
    ]
    ids = [ii for ii in candidates if blocked.isdisjoint(combinations(ii, 2))]
    if (
        len(candidates) != before
        or len(ids) != after
        or any(MASS - sum(edge.saved(list(paths[i])) for i in ii) != mass for ii in ids)
    ):
        raise ValueError("Missing proposals or changed composition")
    return ids


def panel(chains):
    """Make a marker index without inventing fill actions or a paired trade."""
    labels = [policies.marker(ch) for ch in chains]
    if len(labels) != COUNT or any(ch[0] != -1 for ch in chains):
        raise ValueError("Expected the 20 removal markers")
    codes = tuple(sorted(set(labels)))
    index = np.full((1, policies.game.WIDTH), -1, np.int64)
    index[0, : len(labels)] = [codes.index(k) for k in labels]
    index.flags.writeable = False
    return policies.game.Catalog(codes, index)


def minimum_margin(angles, parent, child):
    """Use the measured signed deflections on the old drawing as calibration."""
    if child is None:
        return None
    if set(angles) != {service.key(*axis) for axis in service.AXES}:
        raise ValueError("Incomplete load signs")
    edge.units({"k_A2": parent})
    edge.units({"k_A2": child})
    ratios = {pair: a / b for pair, a, b in zip(service.PAIRS, parent, child, strict=True)}
    forecast = [angles[service.key(pair, s)] * ratios[pair] for pair, s in service.AXES]
    if not all(math.isfinite(x) for x in forecast):
        raise ValueError("Invalid deflection")
    return round(SCALE * min(map(service.margin, forecast)))


def combined(scores, indices):
    total = math.fsum(float(scores[k]) for k in indices)
    if not math.isfinite(total):
        raise ValueError("Nonfinite proposal score")
    return round(SCALE * total)


def winner(rows, scores=None):
    """Resolve ties in physical order even when the candidate list is reversed."""
    candidates = [r for r in rows if r["status"] == "eligible"]
    if not candidates:
        return None

    def points(item):
        return item["margin"] if scores is None else combined(scores, item["paths"])

    def rank(item):
        val = points(item)
        return (val is None, -val if val is not None else 0, tuple(item["paths"]))

    best = min(candidates, key=rank)
    value = points(best)
    return dict(
        paths=list(best["paths"]),
        score=value,
        ties=sum(points(x) == value for x in candidates),
        carbon_sha256=best["carbon_sha256"],
    )


def summary(drawings):
    return {
        k: dict(
            total=len(rows),
            status=dict(Counter(item["status"] for item in rows)),
            no_spring=sum(r["status"] == "eligible" and r["k_A2"] is None for r in rows),
        )
        for k, rows in drawings.items()
    }


def sites(parent, chains, indices):
    old = parent["removed"]
    if (
        not indices
        or sorted(set(indices)) != list(indices)
        or any(type(i) is not int or not 0 <= i < len(chains) for i in indices)
    ):
        raise ValueError("Wrong cut order")
    ids = sorted(old + [j for i in indices for j in chains[i][1]])
    edge.stamp(ids)
    return ids
