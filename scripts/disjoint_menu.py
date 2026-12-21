"""Choose seven mountings per reserved request with no repeated long trajectories."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import turn_exposure as exposure
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import (
    breadth_first_order,
    maximum_flow,
    min_weight_full_bipartite_matching,
)

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

menu = exposure.menu
PLAN = menu.CONFIG.with_name("disjoint-turns.json")
PIN = "0d923edbb401c918e8d8e05621f482b5e089f8a50351bacefbb8897d320e03f4"
OUTPUT = "disjoint-menu.json"


def settings():
    plan = exposure.read(PLAN)
    parent = PLAN.with_name("full-policy.json")
    if (
        digest(PLAN) != PIN
        or plan["exclude"] != list(exposure.NAMES)
        or plan["parent"] != digest(parent)
        or plan["single"]["primary"] != exposure.read(parent)["selection"]["primary"]
        or tuple(plan["conditions"]) != ta.CASES
    ):
        raise ValueError("Changed protocol")
    return plan


def cost(identifier, code):
    message = f"disjoint-turns-v1/{identifier}/{code}".encode()
    return 1 + int.from_bytes(hashlib.sha256(message).digest()[:4], "big")


def graph(links, seen):
    """Sharing any trajectory is equivalent to sharing the near case on this grid."""
    n, a, c = links.shape
    if c != 4 or seen.dtype != bool or np.any(links < 0) or np.any(links >= len(seen)):
        raise ValueError("Unexpected placement table")
    available = ~seen[links].any(-1)
    i, j = np.nonzero(available)
    key = links[i, j, ta.CASES.index("near")]
    groups, h = np.unique(key, return_inverse=True)
    if len(set(zip(i, h, strict=True))) != len(i):
        raise ValueError("Two actions in one question share physical conditions")
    owners = {}
    for row, group in zip(links[i, j], h, strict=True):
        if len(set(row)) != 4 or any(owners.setdefault(v, group) != group for v in row):
            raise ValueError("The near setting does not identify each conflict group")
    return (n, len(groups)), i, j, h


def capacity(shape, i, h, need):
    """Prove a target width infeasible by a set of requests with too few neighbors."""
    n, g = shape
    end = n + g + 1
    a = np.r_[np.zeros(n, int), i + 1, np.arange(g) + n + 1]
    b = np.r_[np.arange(n) + 1, h + n + 1, np.full(g, end)]
    values = np.r_[np.full(n, need), np.full(len(i), n * need + 1), np.ones(g, int)]
    network = csr_matrix((values, (a, b)), shape=(end + 1, end + 1))
    flow = maximum_flow(network, 0, end)
    if flow.flow_value == n * need:
        return int(flow.flow_value), None
    residual = network - flow.flow
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, 0, return_predecessors=False)
    subset = np.sort(reachable[(reachable >= 1) & (reachable <= n)] - 1)
    neighbors = len(np.unique(h[np.isin(i, subset)]))
    if (
        not len(subset)
        or neighbors >= need * len(subset)
        or (n - len(subset)) * need + neighbors != flow.flow_value
    ):
        raise ValueError("No consistent upper bound")
    return int(flow.flow_value), dict(requests=subset.tolist(), groups=neighbors)


def allocate(ids, shape, i, j, h, k):
    """Give each request k slots. Every conflict group can fill at most one slot."""
    n, g = shape
    weights = np.array([cost(ids[a], ta.CODES[c]) for a, c in zip(i, j, strict=True)], np.int64)
    rows = (i[:, None] * k + np.arange(k)).ravel()
    cols = np.repeat(h, k)
    if n * k * 2**32 >= 2**53:
        raise ValueError("Potentially inexact integer costs")
    edges = csr_matrix((np.repeat(weights, k), (rows, cols)), shape=(n * k, g))
    assigned, used = min_weight_full_bipartite_matching(edges)
    if len(assigned) != n * k or len(set(used)) != n * k:
        raise ValueError("Not a full matching")
    codes = {(q, z): a for q, a, z in zip(i, j, h, strict=True)}
    result = np.empty((n, k), int)
    for row, group in zip(assigned, used, strict=True):
        q, slot = divmod(row, k)
        result[q, slot] = codes[q, group]
    return np.sort(result, axis=-1)


def protocol(data, seen, cfg):
    keep = np.flatnonzero([data.positions[r.id] >= 26 for r in data.records])
    ids = [data.records[i].id for i in keep]
    links = data.links[keep]
    shape, i, j, h = graph(links, seen)
    if len(ids) != cfg["requests"] or len(i) != cfg["available"] or shape[1] != cfg["groups"]:
        raise ValueError("Unexpected eligibility or request count")
    k = cfg["size"]
    bound, certificate = capacity(shape, i, h, k + 1)
    if certificate is None:
        raise ValueError("A larger panel was possible")
    assignment = allocate(ids, shape, i, j, h, k)
    used = links[np.arange(len(ids))[:, None], assignment]
    if seen[used].any() or len(np.unique(used)) != len(ids) * k * len(ta.CASES):
        raise ValueError("The selected menu contains an old or repeated trajectory")
    moves = {q: [ta.CODES[c] for c in row] for q, row in zip(ids, assignment, strict=True)}
    request_ids = certificate.pop("requests")
    valid = np.bincount(i, minlength=len(ids))
    return dict(
        protocol=PIN,
        script=digest(Path(__file__)),
        prior=cfg["overlap"],
        order=fingerprint(ids),
        trajectories=int(used.size),
        settings=fingerprint([data.tokens[t] for t in used.flatten()]),
        min_available=int(valid.min()),
        max_available=int(valid.max()),
        attempted_width=k + 1,
        maximum_slots=bound,
        certificate=dict(
            **certificate, ids=[ids[a] for a in request_ids], required=(k + 1) * len(request_ids)
        ),
        total_cost=sum(cost(q, c) for q, choices in moves.items() for c in choices),
        frequency=dict(sorted(Counter(c for choices in moves.values() for c in choices).items())),
        moves=moves,
    )


def build(machines, reports):
    plan = settings()
    previous = reports / exposure.CONFIG
    report, data, masks = exposure.audit(machines, reports)
    if digest(previous) != plan["overlap"] or exposure.read(previous) != report:
        raise ValueError("Different previous placements")
    return protocol(data, masks["including_locked"], plan)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machines", type=Path, default=menu.MACHINES)
    p.add_argument("--reports", type=Path, default=exposure.ROOT)
    p.add_argument("--out", type=Path, default=exposure.ROOT / OUTPUT)
    args = p.parse_args()
    result = build(args.machines, args.reports)
    menu.panel.source.write_once(args.out, result)
    print(result["trajectories"], result["total_cost"], result["maximum_slots"], digest(args.out))
