"""Composition groups, independent balance limits and load-test decisions."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import balanced_rim as results
from nanollm.workshop import balanced_rim as b


def test_controls():
    stock = b.stock()
    controls = {mask: stock.geometry({"mask": mask})[0] for mask in b.five.masks()}
    assert {m: q["excluded"] for m, q in controls.items() if "excluded" in q} == {
        "----E": "imbalance",
        "ABCD-": "imbalance",
        "ABC--": "combined",
        "ABCDE": "combined",
    }
    assert controls["ABCDE"]["combined_A"] == pytest.approx(0.06176391, abs=1e-8)
    assert controls["-----"]["drawing"]["mass_mDa"] == 112264590
    assert stock.tooth == pytest.approx(0.01855648, abs=1e-8)
    assert b.c.mass(stock.driver.atoms) + b.c.mass(stock.make(stock.full).part.atoms) == 112586956


def test_inventory():
    base = b.stock()
    inventory = list(base.variants())
    assert len(inventory) == 5741
    assert len(base.paths) == 32
    assert len(base.moves) == 488
    assert len({b.c.encode(row) for row in inventory}) == len(inventory)
    assert sum(len(r.get("cut", [])) == 3 for r in inventory) == 4702
    seen = set()
    for req in inventory[32:]:
        kind = "swap" if req["fill"] else str(len(req["cut"]))
        if kind in seen:
            continue
        doc, part = base.geometry(req)
        if part is None:
            continue
        seen.add(kind)
        ids, counts = base.apply(req)
        assert b.c.stamp(ids) == doc["carbon_sha256"]
        assert list(b.p.composition(part)) == counts
        assert doc["drawing"]["combined_A"] <= 0.05
        assert np.array_equal(base.make(ids).part.atoms.xyz, part.atoms.xyz)
    assert seen == {"1", "2", "3", "swap"}
    with pytest.raises(ValueError, match="cut set"):
        base.apply(dict(cut=[list(base.paths[0])] * 2, fill=[]))
    with pytest.raises(ValueError, match="exchange"):
        base.apply(dict(cut=[list(base.paths[0])], fill=[1, 2]))


def test_independent_neighborhoods():
    graph = ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (4,))
    paths = [(0, 1), (3,), (4, 5)]
    assert list(b.separated(paths, 3, graph)) == [(k,) for k in paths] + [(paths[0], paths[2])]


def proposal(uid, spring, shaft, mass=825, composition=(4, 6, 5)):
    return dict(
        carbon_sha256=uid,
        drawing=dict(
            mass_mDa=mass,
            composition=list(composition),
            spring_A2=spring,
            shaft_A=shaft,
            near_shaft=shaft <= 0.05,
            combined_A=0.01,
            interior_A=0.05,
        ),
    )


def tiny():
    rows = [dict(mask=k, excluded="imbalance") for k in b.five.masks()]
    rows[0] = dict(mask="-----", **proposal("s", 10, 0.068))
    rows.extend(
        [
            proposal("s", 10, 0.068),
            proposal("w", 10, 0.064),
            proposal("a", 8, 0.024),
            proposal("c", 8, 0.024),
            proposal("u", None, 0.010, 824),
            proposal("d", 9, 0.037, 826),
        ]
    )
    return rows


def test_coincidence_ties_and_rejections():
    rows = tiny()
    q = results.select(rows)
    assert set(q["finalists"]) == {"s", "a", "u", "d"}
    assert q["controls"]["-----"] == "s"
    assert q["pairs"]["825"]["spring"] == "s"
    assert q["pairs"]["825"]["shaft"] == "a"
    assert q["pairs"]["825"]["candidates"] == 4
    assert q["pairs"]["824"]["solved"] == 0
    assert q == results.select(list(reversed(rows)))
    with pytest.raises(ValueError, match="compositions"):
        results.select(rows + [proposal("z", 7, 0.034, composition=(5, 7, 6))])
    with pytest.raises(ValueError, match="different results"):
        results.select(rows + [proposal("s", 6, 0.068)])
    with pytest.raises(ValueError, match="Incomplete"):
        results.select(rows[1:])


def test_leaderboards_and_paired_travel():
    cfg = dict(maximum_shift_A=0.05, reference_pair_mDa=1000, budget_per_thousand=825)
    q = results.select(tiny())
    decisions = {k: dict(status="passed", loaded_mdeg=[23, 25, 23, 24]) for k in q["finalists"]}
    decisions["u"] = dict(status="unresolved", loaded_mdeg=[])
    decisions["a"]["loaded_mdeg"][3] = 29
    report = results.scores(cfg, q, decisions)
    assert report["leaders"]["all"]["any"]["lightest"] == ["a", "s"]
    assert report["leaders"]["all"]["budget"]["total"] == 3
    assert report["leaders"]["all"]["both"]["lightest"] == ["a"]
    assert report["comparison"]["median_mdeg"] == -4
    assert report["comparison"]["outcomes"]["same"] == 1
    assert report["comparison"]["outcomes"]["missing_spring"] == 1
    decisions["a"] = dict(status="failed", loaded_mdeg=[20, 21, 41, 20])
    report = results.scores(cfg, q, decisions)
    assert report["leaders"]["all"]["both"]["minimum_mDa"] is None
    assert report["comparison"]["outcomes"]["spring_only"] == 1
    decisions["a"] = decisions["u"]
    report = results.scores(cfg, q, decisions)
    assert report["comparison"]["outcomes"]["unresolved"] == 1
    assert report["comparison"]["median_mdeg"] is None
    bad = deepcopy(q)
    bad["finalists"]["s"]["mass_mDa"] = 826
    with pytest.raises(ValueError, match="Mismatched"):
        results.scores(cfg, bad, decisions)
    bad = deepcopy(q)
    bad["finalists"]["s"]["combined_A"] = 0.0500001
    with pytest.raises(ValueError, match="Ineligible"):
        results.scores(cfg, bad, decisions)
    decisions["d"]["loaded_mdeg"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        results.scores(cfg, q, decisions)
    decisions.pop("d")
    with pytest.raises(ValueError, match="Grades"):
        results.scores(cfg, q, decisions)


@pytest.mark.skipif(not b.PLAN.is_file(), reason="Awaiting the repeated selection")
def test_restore():
    plan, parts = b.restore(b.digest(b.PLAN))
    assert plan["attempts"] == 5741
    assert len(plan["controls"]) == 32
    assert sum(v is not None for v in plan["controls"].values()) == 28
    assert len(parts) == len(plan["finalists"])
    for uid, part in parts.items():
        assert b.d.f.signature(part) == plan["finalists"][uid]["follower"]
    for key in ("spring", "shaft"):
        for m, choices in plan["pairs"].items():
            uid = choices[key]
            if uid is not None:
                assert plan["finalists"][uid]["mass_mDa"] == int(m)
