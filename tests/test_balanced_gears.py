"""Compare like interiors, preserve exclusions and keep unresolved pairs visible."""

from copy import deepcopy

import pytest

from atompile import balanced_gears as a
from nanollm.workshop import balanced_drawings as g


def test_intersection_and_failure_states():
    plans = g.plans()
    x = a.subsets(plans["chains"])
    assert len(x) == 32
    grades = {
        k: {
            uid: dict(status="passed", loaded_mdeg=[30, -30, 29, -29])
            for uid in plans[k]["finalists"]
        }
        for k in ("chains", "compact")
    }
    q = a.pairs(plans, grades)
    assert q["matched"] == q["resolved"] == q["tied"] == 28
    assert q["maximum_abs_mdeg"] == 0
    uid = q["matches"]["-----"]["carbon_sha256"]
    grades["compact"][uid] = dict(status="unresolved", loaded_mdeg=[])
    uid2 = q["matches"]["A----"]["carbon_sha256"]
    grades["chains"][uid2] = dict(status="failed", loaded_mdeg=[30, -42, 30, -30])
    q = a.pairs(plans, grades)
    assert q["resolved"] == 27 and q["lower"] == 1 and q["maximum_abs_mdeg"] == 12
    assert q["matches"]["-----"]["compact_minus_original_mdeg"] is None
    assert q["status"]["failed"]["passed"] == 1
    del grades["chains"][uid]
    with pytest.raises(ValueError):
        a.pairs(plans, grades)


def test_rebuild_and_detect_changed_masks():
    plans = g.plans()
    stock = a.Stock(*(t.to_pylist() for t in g.stock()))
    masks = a.subsets(plans["chains"])
    small = plans["compact"]["controls"]
    cut = masks["-----"]["body_carbons"]
    normal = stock.build("a", 963, cut)
    compact = stock.build("b", 975, cut)
    assert small["-----"] == masks["-----"]["carbon_sha256"]
    assert normal.pair_mDa - compact.pair_mDa == 1249824
    assert normal.mesh.follower.radius > compact.mesh.follower.radius
    assert (
        a.stamp(compact.mesh.follower) == plans["compact"]["finalists"][small["-----"]]["follower"]
    )
    with pytest.raises(ValueError):
        stock.build("c", 975, cut[::-1])
    with pytest.raises(ValueError):
        stock.build("c", 974, cut)
    with pytest.raises(ValueError):
        a.deletion(dict(mask="ABCDE", carbon_sha256=small["-----"]), masks)
    invalid = deepcopy(plans["chains"])
    invalid["chains"]["D"] = invalid["chains"]["B"]
    with pytest.raises(ValueError):
        a.subsets(invalid)


def test_all_balance_attempts():
    plans = g.plans()
    table, finalists = g.attempts(plans)
    assert len(table) == 5741 and len(finalists) == 68
    rows = table.to_pylist()
    with pytest.raises(ValueError):
        a.inventory(rows[::-1], plans)
    with pytest.raises(ValueError):
        a.inventory(rows[:-1], plans)
    row = next(r for r in rows if r["excluded"] is not None)
    row["error"] = "unexpected"
    with pytest.raises(ValueError):
        a.inventory(rows, plans)
