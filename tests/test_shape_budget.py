"""Dimensions, integer budgets, and inventory checks without simulator inputs."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import shape_budget

    return shape_budget


def test_centers(budget):
    atoms = np.array([[0, 0, 4], [3.0, 4.0, 1], [-3.0, -4.0, 3]])
    terms = budget.measure([6, 1, 1], atoms)
    assert terms == dict(
        atoms=3,
        carbon=1,
        hydrogen=2,
        mass_mDa=14027,
        diameter_A=10.0,
        thickness_A=3.0,
        moment_Da_A2=50.4,
        center_offset_A=0.0,
    )
    # The mechanical axis is fixed. Translating the part off axis changes
    # the sweep and the moment, even when the element counts stay fixed.
    shifted = budget.measure([6, 1, 1], atoms + [0, 1, 0])
    assert shifted["diameter_A"] > terms["diameter_A"]
    assert shifted["moment_Da_A2"] == pytest.approx(50.4 + 14.027)
    assert shifted["center_offset_A"] == 1.0
    assert budget.measure([6, 1, 1], atoms + [0, 0, 1]) == terms
    assert (
        budget.measure([6, 1, 1], np.column_stack((-atoms[:, 1], atoms[:, 0], atoms[:, 2])))
        == terms
    )


@pytest.mark.parametrize(
    "z,x",
    [
        ([], []),
        ([6, 8], [[0, 0, 0], [1, 2, 3]]),
        ([1, 6], [[1, 2, 3]]),
        ([True], [[0, 1, 2]]),
        ([6.0], [[1, 2, 3]]),
        ([6], [[1, 2, np.nan]]),
    ],
)
def test_invalid_inputs(budget, z, x):
    with pytest.raises(ValueError, match="centers"):
        budget.measure(z, x)


def test_exact_cap_and_duplicate_shapes(budget):
    left = {0: dict(mass_mDa=5000), 1: dict(mass_mDa=4500), 2: dict(mass_mDa=4501)}
    right = {0: dict(mass_mDa=5000)}
    costs = budget.pairs(left, right, [(0, 0), (1, 0), (1, 0), (2, 0)])
    assert costs["shapes"] == 3
    assert costs["under_or_at_percent_of_intact"]["95"] == 1
    assert costs["under_or_at_percent_of_intact"]["96"] == 2
    assert costs["first_minimum"] == [1, 0]
    with pytest.raises(ValueError):
        budget.pairs(left, right, [])


def test_catalog(budget):
    data = json.loads(Path("reports/shape-budget.json").read_bytes())
    a, b = (data["rotors"][k] for k in ("S8", "H16"))
    for side, items in (("S8", a), ("H16", b)):
        for row in items:
            assert row["mass_mDa"] == row["carbon"] * 12011 + row["hydrogen"] * 1008
            assert row["atoms"] == row["carbon"] + row["hydrogen"]
            assert 0 <= row["new_hydrogens"] <= row["hydrogen"]
        assert len({p["mask"] for p in items}) == 187
        assert data["parts"][side] == budget.bounds({p["mask"]: p for p in items})
        assert len({p["thickness_A"] for p in items}) == 1
        assert sum(p["original_menu"] for p in items) == 44
        for mask in (0, 128, 832, 963, 975):
            physical = budget.tooth_rows.variant(side, mask)
            z = physical.part.atoms.numbers
            xyz = physical.part.atoms.xyz
            r = next(k for k in items if k["mask"] == mask)
            assert r["atoms"] == len(z)
            assert r["new_hydrogens"] == len(physical.caps)
            assert r["mass_mDa"] == sum(12011 if k == 6 else 1008 for k in z)
            assert r["diameter_A"] == pytest.approx(2 * physical.part.radius, abs=6e-9)
            assert r["thickness_A"] == pytest.approx(np.ptp(xyz[:, 2]), abs=6e-9)
            assert r["moment_Da_A2"] == pytest.approx(physical.part.inertia, abs=6e-6)
    pair = data["pairs"]["all_rows"]
    assert pair["shapes"] == 34969
    m = np.add.outer([r["mass_mDa"] for r in a], [r["mass_mDa"] for r in b])
    assert np.unique(m).size == pair["distinct_masses"]
    assert pair["min_mDa"] == m.min() == 131865376
    assert pair["first_minimum"] == [975, 975]
    for key, value in pair["under_or_at_percent_of_intact"].items():
        assert int(np.count_nonzero(m * 100 <= int(key) * m[0, 0])) == value
    assert data["pairs"]["rebuild"]["shapes"] == 3
    assert data["pairs"]["shims"]["shapes"] == 1
