"""Check the inventory on the existing nine-hole fixture and one real cut."""

import json

import pytest

from nanollm.workshop import edge_trimming as e

a = e.api


def test_geometry_and_measured_chain():
    cfg = e.settings()
    assert cfg["base"] == a.BASE
    plan = json.loads(e.s.PLAN.read_bytes())
    x = a.first(plan)
    paths = e.p.removable(x["removed"])
    assert len(paths) == 24
    child = e.evaluate((x["removed"], x["mass_mDa"], paths[0]))
    assert child["status"] == "measured"
    assert a.rank("weakest", x, child)[0] >= 0 and a.rank("mean", x, child)[0] >= 0
    proposal = a.next_body(x, child)
    driver, body = e.s.c.stock()
    built = body.build(proposal["removed"])
    assert proposal["mass_mDa"] == e.s.c.mass(driver.atoms) + e.s.c.mass(built.part.atoms)
    sites, first, second = e.s.spring.v.edges(built.part.atoms.numbers, built.part.bonds)
    xyz = built.part.atoms.xyz[sites]
    k, _ = e.s.spring.sectors.equilibrium(xyz, first, second, e.s.spring.combinations(xyz))
    assert child["k_A2"] == pytest.approx(k, abs=6e-9)
    with pytest.raises(ValueError):
        e.evaluate((x["removed"], x["mass_mDa"] + 1, paths[0]))
    with pytest.raises(ValueError):
        a.next_body(proposal, child)


def test_reverse_canonical_order():
    plan = json.loads(e.s.PLAN.read_bytes())
    parent = a.first(plan)

    def fake(function, items):
        return [
            dict(chain=list(c), status="measured", caps=3, k_A2=parent["k_A2"]) for _, _, c in items
        ]

    x, y = (e.explore(plan, "mean", fake, v, limit=1) for v in (False, True))
    assert x == y
    assert len(x[0]["options"][x[0]["pick"]]["chain"]) == 10
    with pytest.raises(ValueError, match="Early"):
        e.check(plan, "mean", x)
    with pytest.raises(ValueError, match="Missing"):
        e.check(plan, "mean", [dict(step=0, before=a.BASE, options=[], pick=None)])
