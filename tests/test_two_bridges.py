"""Check exact fractional compliance changes and enumeration without fitting a model."""

from fractions import Fraction

import numpy as np
import pytest

from atompile import two_bridges as b
from scripts.workshop import two_bridges as scan


def test_config():
    cfg = b.config()
    assert sum(b.SIZES.values()) == 2424022
    assert b.PAIRS + 44 == 97 * 96 // 2
    for item in cfg["levels"]:
        assert b.rf.cut.MASS - 12011 * item["carbon"] - 1008 * 8 == item["mass_mDa"]


def test_rounding():
    for m in range(-20, 21):
        for n in range(1, 18):
            assert b.closest(m, n) == round(Fraction(m, n))
    with pytest.raises(ValueError):
        b.closest(2, 0)
    assert b.change([100.0, 200.0, 300.0, 500.0], [200.0, 100.0, 400.0, 500.0]) == [
        -50000000,
        100000000,
        -25000000,
        0,
    ]


def test_single_and_pair_terms(monkeypatch):
    keys = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    monkeypatch.setattr(b, "experiments", lambda f: keys)
    f = dict(chains=[[-1, [1, 2]], [-1, [3, 4]], [1, [5, 6]]], k_A2=[200.0] * 4)
    rows = []
    for j, (key, x) in enumerate(zip(keys, [100.0, 100.0, None, 50.0, 180.0, None], strict=True)):
        sign = sum(f["chains"][i][0] for i in key)
        rows.append(
            dict(
                ids=list(key),
                sites=b.stamp(j),
                geometry="eligible",
                k_A2=[x] * 4 if x else None,
                net_atoms=sign * 2,
                net_bonds=sign * 3,
            )
        )
    terms, missing = b.expansion(f, rows)
    assert missing == 3
    assert terms[0] == terms[1] == terms[3] == [b.SCALE] * 4
    assert terms[2] == terms[4] == terms[5] == [0] * 4
    rows[1]["geometry"] = "imbalance"
    assert b.expansion(f, rows) == (terms, missing)
    rows[1]["net_bonds"] -= 1
    with pytest.raises(ValueError):
        b.expansion(f, rows)


def test_angular():
    features = {
        "angles_mdeg": {
            pair + sign: val for pair in b.AXES for sign, val in (("+", 25.0), ("-", 30.0))
        }
    }
    # Check both limits, including clipping of the effective compliance.
    a = np.array([[0, b.SCALE, -b.SCALE, 5 * b.SCALE]], np.int64)
    np.testing.assert_array_equal(
        b.angular(features, a), [[5 * b.SCALE, -20 * b.SCALE, -1375000000, -80 * b.SCALE]]
    )
    first = np.zeros((97, 4), np.int64)
    second = np.zeros((97, 97, 4), np.int64)
    first[0] = b.SCALE // 10
    second[0, 1] = b.SCALE // 10
    u, v = b.factors((first, second), features, np.array([[0, 1], [0, 2]], np.uint8))
    np.testing.assert_array_equal(u, [[7 * b.SCALE] * 4] * 2)
    np.testing.assert_array_equal(v, [[4 * b.SCALE] * 4, [7 * b.SCALE] * 4])
    with pytest.raises(ValueError):
        b.factors((first, second), features, np.array([[2, 1]]))


def test_program_ids():
    assert b.action([1, 2, 3, 4, 5, 6, 20, 96]) == [1, 2, 3, 4, 5, 6, 0, 76]
    for bad in (
        [1, 2, 3, 4, 5, 20, 21, 22],
        [0, 0, 1, 2, 3, 4, 5, 6],
        [1, 2, 3, 4, 5, 6, 20, 20],
        [1, 2, 3, 4, 5, 6, 20, 97],
        [0, 1],
    ):
        with pytest.raises(ValueError):
            b.action(bad)


def test_failed_resume(tmp_path):
    row = dict(ids=[1], geometry="eligible", sites="e" * 64, net_atoms=-4, net_bonds=-7, k_A2=None)
    for mode in scan.MODES:
        path = scan.location(tmp_path, mode, 0)
        path.parent.mkdir()
        group = [dict(row, geometry="imbalance" if mode == "repeat" else "eligible")]
        value = dict(study="sample", chunk=0, rows=group, sha256=b.stamp(group))
        scan.save(path, b.encode(value), 4000)
    with pytest.raises(ValueError, match="Different spring"):
        scan.collect(tmp_path, [(1,)], "sample")


@pytest.mark.skipif(not b.INTERACTIONS.exists(), reason="Await interaction measurements")
def test_data():
    doc = b.locked(b.digest(b.INTERACTIONS))
    assert len(doc["terms"]) == len(doc["inputs"]) == b.COUNT
    assert doc["missing_terms"] >= doc["unresolved"]
    a, p = b.arrays(doc)
    assert a.shape == (97, 4) and p.shape == (97, 97, 4)
    assert np.array_equal(p, p.transpose(1, 0, 2))
