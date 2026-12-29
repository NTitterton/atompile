"""Find exact route counts in the original carbon graph and return witnesses."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

from atompile import bond_routes as check


def recover(flow, start, goal, count, n):
    """Extract one simple route at a time from positive integral flows."""
    moves = defaultdict(dict)
    for (a, b), v in flow.todok().items():
        if v > 0:
            moves[int(a)][int(b)] = int(v)
    paths = []
    for _ in range(count):
        previous = {start: None}
        queue = deque([start])
        while goal not in previous and queue:
            u = queue.popleft()
            for v in sorted(moves[u]):
                if v not in previous and moves[u][v]:
                    previous[v] = u
                    queue.append(v)
        if goal not in previous:
            raise ValueError("Lost a route")
        ids = []
        j = goal
        while j != start:
            i = previous[j]
            moves[i][j] -= 1
            if i < n:
                ids.append(i)
            j = i
        paths.append(ids[::-1])
    return paths


def solve(graph, kind):
    """Split vertices only when measuring site-disjoint paths."""
    if kind not in ("sites", "bonds"):
        raise ValueError("Unknown resource")
    if not graph.hub or not graph.rim or not graph.hub.isdisjoint(graph.rim):
        raise ValueError("Empty or overlapping terminals")
    n = 1 + max(graph.hub | graph.rim | {v for edge in graph.edges for v in edge})
    by_site = kind == "sites"
    offset = n if by_site else 0
    source = n + offset
    end = source + 1
    limit = 1 + max(n, len(graph.edges))
    arcs = []
    candidates = []
    if by_site:
        for i in range(n):
            arcs.append((i, i + n, 1))
            candidates.append((i, i + n, i))
    for a, b in sorted(graph.edges):
        weight = limit if by_site else 1
        arcs.extend([(a + offset, b, weight), (b + offset, a, weight)])
        if not by_site:
            candidates.extend([(a, b, [a, b]), (b, a, [a, b])])
    arcs.extend((source, i, limit) for i in sorted(graph.hub))
    arcs.extend((j + offset, end, limit) for j in sorted(graph.rim))
    a, b, v = np.array(arcs, dtype=np.int64).T
    capacity = coo_matrix((v, (a, b)), shape=(end + 1, end + 1)).tocsr()
    answer = maximum_flow(capacity, source, end, method="dinic")
    residual = capacity - answer.flow
    residual.eliminate_zeros()
    reachable = set(breadth_first_order(residual, source, return_predecessors=False).tolist())
    if end in reachable:
        raise ValueError("Not maximal")
    cut = [label for i, j, label in candidates if i in reachable and j not in reachable]
    npaths = int(answer.flow_value)
    paths = recover(answer.flow, source, end, npaths, n)
    proof = dict(count=npaths, paths=paths, cut=cut)
    check.verify(graph, kind, proof)
    return proof
