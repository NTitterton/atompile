"""Lock the arc selection on menu identifiers and paired support sites."""

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import flex_panel as p


@pytest.fixture(scope="module")
def group():
    return p.group()


def test_selection(group):
    selected, by_id = group
    assert selected == p.select(list(reversed(list(by_id.values()))))
    assert len(by_id) == 440
    assert len(selected) == 6
    assert all(len(r["shapes"]) == 7 for r in selected)
    assert sum(r["group"] for r in selected) == len(by_id)
    assert set(j for r in selected for j in r["arcs"]) == set(range(8))
    for r in selected:
        a, b = r["arcs"]
        assert b == a + 4
        assert all(
            p.code(r["id"]) <= p.code(t["id"])
            for t in by_id.values()
            if (r["branch"], r["seed"]) == (t["branch"], t["seed"])
        )
    with pytest.raises(ValueError, match="repeated"):
        p.select([*by_id.values(), next(iter(by_id.values()))])
    with pytest.raises(ValueError, match="Empty"):
        p.select([r for r in by_id.values() if r["branch"] == "fixed"])


def test_sites_and_mass(group):
    selected, by_id = group
    q = selected[1]
    row = by_id[q["id"]]
    source = p.rotor(row, "parent")
    for arm in p.ARMS:
        r = p.rotor(row, arm)
        assert np.array_equal(np.bincount(r.atoms.numbers), np.bincount(source.atoms.numbers))
        for j in q["arcs"]:
            assert p.common(p.Fixture.build(r, j)) == p.common(p.Fixture.build(source, j))
    with pytest.raises(ValueError, match="physical"):
        p.rotor(row, "A1")
    with pytest.raises(ValueError, match="drawing"):
        p.rotor(dict(row, carbon_sha256="0" * 64), "parent")
    with pytest.raises(ValueError, match="composition"):
        p.rotor(dict(row, counts=[0, 0, 0]), "A")


def test_public_selection():
    doc = json.loads(Path("reports/sector-flex-plan.json").read_bytes())
    assert doc == p.plan()
    with pytest.raises(ValueError, match="selection"):
        p.checked("0" * 64)
