"""Recover the contribution of the local group at the two different seated poses."""

import pytest

from atompile import tooth_change as a


def obs(u, g):
    return dict(total_pN_nm=[u, 925.0], group_pN_nm=[g, 0.0])


def test_separation():
    aa, ba, ab, bb = obs(10, 1), obs(8, -1), obs(19, 3), obs(25, 9)
    effect = a.compare(aa, ba, ab, bb)
    assert effect["change_pN_nm"] == 15
    assert effect["cut_pN_nm"] == 2
    assert effect["seat_pN_nm"] == 13
    assert effect["interaction_pN_nm"] == 8
    other = a.compare(bb, ab, ba, aa)
    for key in ("change_pN_nm", "seat_pN_nm", "cut_pN_nm"):
        assert other[key] == -effect[key]
    bb["group_pN_nm"][1] = 7
    with pytest.raises(ValueError, match="Inconsistent"):
        a.compare(aa, ba, ab, bb)


def test_energy():
    r = obs(23, 15)
    r.update(derivatives_pN_nm=[[20, 23], [925, 925]], estimate_pN_nm=[24, 925])
    assert a.difference(r) == 1
    r["estimate_pN_nm"] = [25, 925]
    with pytest.raises(ValueError):
        a.difference(r)
    r["total_pN_nm"] = []
    with pytest.raises(ValueError):
        a.difference(r)


def test_missing_windows():
    with pytest.raises(ValueError, match="intervention"):
        a.analyze("3" * 16, [], [])
