import copy

import pytest

from nanollm.posttrain.uncertainty import sensitivity


def problem(a, b, correct):
    rows = []
    for i, group in enumerate(["A", "A", "A", "B"]):
        rows.append(
            dict(
                task="gear",
                group=group,
                id=str(i),
                utility=a if group == "A" else b,
                answer="220",
                moves=["440"],
            )
        )
    for i, label in enumerate(correct):
        rows.append(
            dict(
                task="angle",
                group="metal" if i < 2 else "gas",
                id=f"q{i}",
                answer="a",
                moves=["a" if label else "b"],
            )
        )
    return rows


def test_resampling_preserves_paired_and_unequal_group_weights():
    left = [problem(1, -1, (1, 1, 0)), problem(1, 1, (0, 0, 1))]
    right = [problem(-1, -1, (0, 0, 0)), problem(-1, -1, (0, 0, 0))]
    weights = dict(gear=0.8, science=0.2)
    r = sensitivity(left, right, weights, draws=507)
    assert r["paired_seeds"] == pytest.approx([0.4 + 0.2 * 2 / 3, 0.8 + 0.2 / 3])
    assert r["difference"] == pytest.approx(0.7)
    assert r["without_group"] == pytest.approx(dict(A=0.5, B=0.9))
    assert r["unique_groups"] == 4
    assert r["percentiles"]["5"] < 0.7 < r["percentiles"]["95"]
    same = sensitivity(left, left, weights, draws=31)
    assert same["difference"] == same["fraction_positive"] == 0
    assert set(same["percentiles"].values()) == {0}
    bad = copy.deepcopy(left)
    bad[1][0]["id"] = "unexpected"
    with pytest.raises(ValueError, match="Misaligned"):
        sensitivity(left, bad, weights, draws=10)
