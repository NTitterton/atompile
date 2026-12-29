"""Both integration steps, both motors and all sixteen follower teeth count."""

from copy import deepcopy

import pytest

from atompile import tooth_motion as q


def panel(a, b):
    def row(i, passed, torque):
        return dict(
            ok=passed,
            blocked=False,
            passed=passed,
            mean_torque_pN_nm=torque + i,
            power_nW=4,
            supply_eV=50,
            status="completed",
            rejected=[] if passed else ["slow"],
        )

    return {
        step: {(i, "speed", "moving_forward"): row(i, x, z) for i, x in enumerate(flags)}
        for step, flags, z in zip(q.PANELS, [a, b], [910, 920], strict=True)
    }


def test_pairs_on_full_cycle():
    indices = [q.indices(j) for j in range(16)]
    assert indices[:2] == [(0, 5, 5), (1, 5, 4)]
    assert indices[8] == (0, 13, 13)
    assert len({v[2] for v in indices}) == 16
    assert len(set(q.cases(["x", "y"]))) == 64


@pytest.mark.parametrize("bad", [16, -1, True, 1.0, None])
def test_bad(bad):
    with pytest.raises(ValueError):
        q.indices(bad)


def test_signed_comparison():
    a = panel([True, True, True, False], [True, True, False, True])
    b = panel([True, True, True, False], [False, True, True, False])
    b[q.PANELS[1]][1, "speed", "moving_forward"]["mean_torque_pN_nm"] = 887.0
    x = q.compare(a, b)
    assert x["change"] == 0 and x["matched"] == 1
    assert x["gained"] == [[2, "speed", "moving_forward"]]
    assert x["lost"] == [[0, "speed", "moving_forward"]]
    assert x["neither"] == 1
    assert x["change_pN_nm"] == {"5fs": 0.0, "1.25fs": -34.0, "lower": -24.0}
    d = q.describe(a)
    assert d["passing_both"] == 2 and d["first_only"] == 1 and d["second_only"] == 1
    assert d["guaranteed_pN_nm"] is None and d["violations"]["5fs"] == {"slow": 1}
    assert d["by_pair"] == [1, 1] + [0] * 14


def test_no_matches_and_missing():
    x = panel([True], [True])
    y = panel([True], [False])
    info = q.compare(x, y)
    assert info["matched"] == 0 and info["reference_pN_nm"]["lower"] is None
    assert info["change"] == -1
    assert q.describe(x)["guaranteed_pN_nm"] == 910
    broken = deepcopy(y)
    broken[q.PANELS[1]].clear()
    with pytest.raises(ValueError):
        q.compare(x, broken)
    with pytest.raises(ValueError):
        q.service(y, "slow")
