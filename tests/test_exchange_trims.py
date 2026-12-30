"""Recreate the compact parents and replay physical changes from the public plan."""

from copy import deepcopy

import pytest

from nanollm.workshop import trim_exchange as t


def test_sites():
    _, d = t.inputs()
    for k, n in zip(t.api.PARENTS, t.api.COUNTS, strict=True):
        row = d["drawings"][k]
        ids = row["removed"]
        assert len(t.cp.p.choices(ids)) == n
        gear = t.f.stock()[1].build(ids).part
        assert len(gear.atoms) == row["follower_atoms"]


def test_published():
    if not t.PLAN.exists():
        pytest.skip("Awaiting the two inventories")
    cfg, d = t.inputs()
    plan, menus = t.frozen(t.digest(t.PLAN))
    for menu in menus:
        case = plan["cases"][menu["id"]]
        parent = d["drawings"][menu["id"]]
        for i in (0, len(menu["pairs"]) - 1):
            child = case["children"][i]
            ids = t.api.game.edit(menu, i, parent["removed"])
            assert (
                t.solve((ids, child["carbon_sha256"], case["mass_mDa"], case["composition"]))
                == child
            )
        modified = deepcopy(plan)
        modified["cases"][menu["id"]]["children"][0]["carbon_sha256"] = menu["parent"]
        with pytest.raises(ValueError):
            t.api.inventory(cfg, d, modified)
        modified = deepcopy(plan)
        modified["cases"][menu["id"]]["children"][0]["k_A2"] = [1.0] * 3
        with pytest.raises(ValueError):
            t.api.inventory(cfg, d, modified)
    with pytest.raises(ValueError):
        t.frozen("1" * 64)
