"""Cover reference matching, drift, abstention and finite shape comparisons."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import rim_patch as m
from atompile.fetch import digest

SHAPE = np.array([[1.0, 0, 0], [0, 2, 0], [0, 0, 3]])
A = dict(A=0.0, B=1.0)
B = dict(A=1.0, B=0.0)
C = dict(A=0.53, B=0.58)


def test_distances():
    start = m.lengths(SHAPE)
    np.testing.assert_allclose(start, m.lengths(SHAPE[:, [2, 0, 1]] + 5))
    assert m.compare(start, start * 2, start) == dict(A=0.0, B=1.0, progress=0.0)
    assert m.compare(start, start * 2, start * 2) == dict(A=1.0, B=0.0, progress=1.0)
    halfway = m.compare(start, start * 2, start * 1.5)
    assert halfway["progress"] == pytest.approx(0.5) and m.label(halfway, 0.4) == "other"
    with pytest.raises(ValueError):
        m.compare(start, start, start + 1)
    with pytest.raises(ValueError):
        m.compare(start, start + 1, start[:-1])
    with pytest.raises(ValueError):
        m.lengths(np.full((4, 3), np.inf))


def test_same_drawing():
    part = dict(atomic_numbers=[1, 6, 1], positions_angstrom=SHAPE.tolist())
    sites = m.addresses(part)
    part["positions_angstrom"].reverse()
    assert m.addresses(part) == sites[::-1]
    part["positions_angstrom"][0] = part["positions_angstrom"][-1]
    with pytest.raises(ValueError):
        m.addresses(part)


def test_label():
    assert m.label(dict(A=0.1, B=0.9), 0.1) == "A"
    assert m.label(dict(B=0.25, A=0.75), 0.25) == "B"
    assert m.label(A, 0.4) == "A"
    assert m.label(None, 0.4) == "missing"
    with pytest.raises(ValueError):
        m.label(A, 0.5)
    with pytest.raises(ValueError):
        m.label(dict(A=0.25, B=0.25), 0.25)


def test_fraction():
    assert m.fraction(SHAPE, SHAPE + 1, [2]) == pytest.approx(1 / 3)
    assert m.fraction(SHAPE, 2 * SHAPE, [0, 1]) == pytest.approx(5 / 14)
    assert m.fraction(SHAPE, SHAPE, [1]) is None
    for indices in ([1, 1], [3], [-1]):
        with pytest.raises(ValueError):
            m.fraction(SHAPE, SHAPE + 1, indices)


def test_unresolved():
    def case(initial, end, back):
        return dict(states={m.ZERO: initial, m.OFF: end}, valid=back is not None, returns=back)

    rows = [
        case(A, B, False),
        case(B, B, True),
        case(C, C, True),
        case(None, None, None),
        case(A, A, True),
        case(B, None, None),
    ]
    r = m.summarize(rows, 0.25)
    assert r["n"] == sum(r["shapes"].values()) == 6
    assert r["abstain"] == 2 and r["unresolved"] == 2
    assert r["always"] == 3 and r["never"] == 1
    assert r["correct"] == 2 and r["wrong"] == 1
    assert r["returned"] == {"A->A": 1, "B->B": 1, "other->other": 1}
    with pytest.raises(ValueError):
        m.summarize([case(None, None, True)], 0.1)


def test_joins():
    path = Path("configs/rim-patch.json")
    assert digest(path) == m.RULES
    cfg = json.loads(path.read_bytes())
    pilot = Path("reports/rim-patch-plan.json")
    if not pilot.exists():
        pytest.skip("Need site correspondence")
    info = json.loads(pilot.read_bytes())
    assert info["rules"] == m.RULES and len(info["links"]) == cfg["cases"] + 1 == 89
    assert info["common"] == 10552 and len(info["mask"]) == len(set(info["mask"])) == 952
    assert info["core"] == cfg["sites"]["core"]
    assert set(info["core"]) <= set(info["mask"])
    assert info["links"][cfg["parent"]]["core"] == info["core"]
    assert len({v["drawing"] for v in info["links"].values()}) == 89
    assert all(len(set(v["core"])) == 29 for v in info["links"].values())
    assert info["pairs"] == 406
    assert info["scale_A"] == pytest.approx(0.071159368275443)
    assert np.round(info["gap_A"], 5).tolist() == [1.9385, 1.99059]


def test_measured():
    out = Path("reports/rim-patch.json")
    if not out.exists():
        pytest.skip("Awaiting full repeated screening")
    report = json.loads(out.read_bytes())
    screen = Path("reports/return-exchange-screen.json")
    assert report["plan"] == digest(Path("reports/rim-patch-plan.json"))
    assert report["screen"] == digest(screen)
    cases = json.loads(screen.read_bytes())["readings"]
    rows = report["rows"]
    assert [r["move"] for r in rows] == list(range(88))
    assert len({r["gear"] for r in rows}) == 88
    for case, row in zip(cases, rows, strict=True):
        valid = case["valid"] and case["back"]["status"] == "resolved"
        assert valid == row["valid"]
        assert (case["returns"] if valid else None) == row["returns"]
        assert case["passed"] == row["passed"]
        if row["patch_share"] is not None:
            assert 0 <= row["patch_share"] <= 1 + 1e-12
        for measure in row["states"].values():
            if measure is not None:
                np.testing.assert_allclose(
                    2 * measure["progress"], 1 + measure["A"] ** 2 - measure["B"] ** 2, atol=1e-9
                )
    assert report["primary"] == m.summarize(rows, 0.25)
    assert report["sensitivity"] == [m.summarize(rows, k) for k in (0.1, 0.4)]
