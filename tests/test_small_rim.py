"""Every minimum H16 rim, with the same protected shaft and deletion sets."""

import numpy as np
import pytest

from nanollm.workshop import small_rim as s

PLAN = "dff55d11eb916eb7e419fe14ceeec2d44ea99e083eaf40dfd6994d3cd05f1eb3"


def test_minimum():
    q = s.minimum()
    assert (q["shapes"], q["distinct"]) == (187, 9)
    assert q["minimum"] == [204, 460, 461, 716, 718, 972, 973, 974, 975]
    assert round(q["diameter_A"], 8) == 104.15504692
    with pytest.raises(ValueError):
        s.spans(0)


def test_mapping():
    base = s.rows.variant("H16", 963)
    cut = s.rows.variant("H16", 204)
    ids = s.deletion_ids()["240317-refresh-296"]
    original = s.to_original(base, ids)
    target = s.in_part(cut, original)
    assert len(ids) == 1744
    assert not np.array_equal(ids, target)
    np.testing.assert_array_equal(cut.part.atoms.xyz[target], base.part.atoms.xyz[ids])
    with pytest.raises(ValueError):
        s.in_part(cut, np.array([cut.removed[0]]))
    for bad in [ids[::-1], ids.astype(float), np.array([-1]), np.array([len(base.retained)])]:
        with pytest.raises(ValueError):
            s.to_original(base, bad)


def test_same_stock():
    pairs, docs = s.fleet()
    assert len(pairs) == 40 and sum(map(len, pairs.values())) == 76
    for name, row in docs.items():
        ref = docs["963." + row["name"]]
        assert row["deleted_intact_ids"] == ref["deleted_intact_ids"]
        assert row["body_saving_mDa"] == ref["body_saving_mDa"]
        rig = pairs[name]["fixed"]
        assert rig.vector[2:] == [81.5, -5.75, 5]
        follower = rig.assembly()[0].follower
        assert s.f.signature(follower) == row["follower"]
        assert s.c.mass(follower.atoms) + 39323624 == row["mass_mDa"]
        if row["mask"] == 963:
            assert set(pairs[name]) == {"fixed"}
        else:
            b = pairs[name]["closer"]
            assert b.span - rig.machine.follower.radius == pytest.approx(
                81.5 - ref["diameters_A"][1] / 2
            )
            assert (
                row["mounts"]["closer"]["envelope_A"][0]
                < row["envelope_A"][0]
                < ref["envelope_A"][0]
            )
            assert row["diameters_A"][1] == pytest.approx(104.15504692)
            assert row["envelope_A"][2] == ref["envelope_A"][2]
            for m in (90, 100):
                assert (m in row["mass_limits"]) == (100 * row["mass_mDa"] <= m * 136335168)


def test_plan():
    data = s.sealed(PLAN)
    assert data["pairs"] == 40
    assert data["launches"] == 9728
    assert data["prior_launches"] == 256
    assert data["new_cycles"] == 36
    with pytest.raises(ValueError, match="Freeze"):
        s.sealed("not-this-one")
