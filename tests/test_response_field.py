"""Use already-solved exchanges inside Four Cuts to check trial displacement bounds."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
from nanollm.workshop import evolving_paths as g

p, s, e = g.p, g.study, g.field


def examples(stock, root):
    f = Path("reports/four-cuts-list.json")
    doc = s.read(f, s.plan()["sources"][str(f)], 12_000_000)
    solved = {x["carbon_sha256"]: x for x in doc["drawings"]["four"] if x["status"] == "eligible"}
    ids = stock.roots[root]["removed"]
    return {
        a: solved[k]
        for a in p.choices(ids)
        if (k := s.cut.edge.stamp(a.indices(ids).tolist())) in solved
    }


def test_frozen_and_relaxed_bounds():
    stock = s.stock()
    root = s.STARTS[1]
    parent = stock.roots[root]
    ids = parent["removed"]
    candidates = examples(stock, root)
    assert len(candidates) == 9
    for move in candidates:
        assert not stock.witness(move.indices(ids).tolist())
    k = parent["k_A2"]
    lower = e.estimate(ids, k, stock.features, list(candidates))
    raised = e.estimate(ids, k, stock.features, list(candidates), radius=2)
    wider = e.estimate(ids, k, stock.features, list(candidates), radius=s.RADIUS, outside=True)
    for a, t in candidates.items():
        base = np.asarray(lower[a].lower)
        closer = np.asarray(raised[a].lower)
        wide = np.asarray(wider[a].lower)
        true = 1 / np.asarray(t["k_A2"])
        assert np.all(base <= closer + 1e-12) and np.all(closer <= wide + 1e-12)
        assert np.all(wide <= true + 1e-10)
        assert lower[a].margin >= raised[a].margin >= wider[a].margin >= t["margin"]
    with pytest.raises(ValueError):
        e.displacements(ids, [0] * 4)
    with pytest.raises(ValueError):
        e.neighborhood(next(iter(candidates)).remove, 11)
    with pytest.raises(ValueError):
        e.neighborhood(next(iter(candidates)).remove, True)


def test_rebuild_active_edges_on_old_drawings():
    stock = s.stock()
    parent = stock.roots[s.STARTS[2]]
    ids = parent["removed"]
    links = p.links()
    _, body = p.c.stock()
    keep, extra = e.movable()
    assert np.all(keep[body.allowed]) and np.any(keep & ~body.allowed)
    before = links.availability(ids)
    for move in examples(stock, s.STARTS[2]):
        changed = move.indices(ids)
        after = links.availability(changed)
        zone = e.neighborhood((*move.remove, *move.fill), s.RADIUS, outside=True)
        assert set(move.fill).issubset(zone)
        assert np.all((body.r[list(zone)] > 10) & (body.r[list(zone)] < 40))
        edges = np.unique(
            np.concatenate([extra[i] if i in extra else links.by_site[i] for i in zone])
        )
        assert not set(np.flatnonzero(after != before)).difference(edges.tolist())
        local = before.copy()
        for chain, change in ((move.remove, 1), (move.fill, -1)):
            terms, amount = links.terms(chain)
            local[terms] += change * amount
        assert np.array_equal(local, after)
        direct = links.matrix[:, (np.array(zone)[:, None] * 3 + np.arange(3)).ravel()].tocoo()
        assert set(np.unique(direct.row)) <= set(edges)


@pytest.mark.skipif(not s.ROOTS.is_file(), reason="No registered starting menus yet")
def test_reported_calibration():
    records = s.registered(g.digest(s.ROOTS))
    assert len(records["calibration"]) == 10
    for key in ("edit0", "edit2", "mobile10"):
        data = records["calibration"][key]
        assert len(data) == 36
        correct = [
            (a["actual"] - b["actual"]) * (a["forecast"] - b["forecast"]) > 0
            for a, b in combinations(data, 2)
            if a["root"] == b["root"]
        ]
        assert len(correct) == 151
        assert sum(correct) == {"edit0": 103, "edit2": 106, "mobile10": 123}[key]
        errors = [row["forecast"] - row["actual"] for row in data]
        assert min(errors) > 0
        assert (
            round(sum(errors) / len(errors) / s.cut.SCALE, 5)
            == {"edit0": 3.06716, "edit2": 1.83742, "mobile10": 0.65571}[key]
        )
