"""Exact anchored expansion and the difference between two kinds of interaction."""

from itertools import combinations

import numpy as np
import pytest

from atompile import tooth_interactions as ix
from scripts.workshop import tooth_interactions as study


def test_moving_target_without_interaction_at_any_setting():
    # Both single changes make the current worst outcome worse.
    # The full drawing nevertheless wins because a different setting becomes limiting.
    rows = [[20, 19, 19], [19, 22, 14], [19, 14, 22], [18, 17, 17]]
    result = ix.analyze(rows, ["00", "10", "01", "11"])
    assert result["measured"] == result["sum_before_maximizing"] == -2
    assert result["sum_of_worst_changes"] == 4
    assert result["maximization_gap"] == -6 and result["within_setting_gap"] == 0
    assert result["single_witnesses"] == [1, 2]
    assert result["orders"][0]["incorrect_settings"] == 0
    assert result["paths"]["temporary_increase"] == 2
    assert result["paths"]["strict_blocks"] == 2
    assert result["paths"]["block_path"] == [0, 3]


def test_real_pair_effect_with_fixed_setting():
    doc = ix.analyze([[11], [13], [12], [7]], ["00", "10", "01", "11"])
    assert doc["maximization_gap"] == 0
    assert doc["within_setting_gap"] == -7
    assert doc["paths"]["least_peak_path"] == [0, 2, 3]
    assert doc["orders"][0]["measured_excess"] == 4
    assert doc["orders"][1]["choice"] == 3
    assert doc["orders"][1]["incorrect_settings"] == 0


def test_ties_and_path_constraints():
    doc = ix.analyze([[11], [8], [8], [12]], ["00", "10", "01", "11"])
    assert doc["orders"][-1]["choice"] == 2
    assert doc["paths"]["strict_blocks"] is None
    assert doc["paths"]["temporary_increase"] == 1
    paths = ix.paths([11, 11, 11, 10], 2)
    assert paths["monotone"] == 2 and paths["strict"] == 0 and paths["strict_blocks"] == 2
    paths = ix.paths([91 - i for i in range(32)], 5)
    assert paths["permutations"] == paths["strict"] == 120
    assert paths["strict_blocks"] == 1


def test_fifth_order_and_overflow_bound():
    a = np.zeros((32, 3), dtype=np.int64)
    a[-1, 2] = (2**63 - 1) // 243
    assert np.array_equal(ix.terms(a), a)
    assert not ix.combine(ix.terms(a), 4).any()
    assert np.array_equal(ix.combine(ix.terms(a), 5), a)
    a[1, 0] = a[-1, 2] + 1
    with pytest.raises(ValueError):
        ix.terms(a)


@pytest.mark.parametrize("data", [[], [[1]], [[1], [2], [3]], [[-1], [0]], [[1.0], [2.0]]])
def test_refuse_missing_and_invalid(data):
    with pytest.raises(ValueError):
        ix.terms(data)


def test_signs_against_direct_inclusion_exclusion():
    rng = np.random.default_rng(524)
    costs = rng.integers(0, 512 * 6_000_000**2, (32, 4), dtype=np.int64)
    effects = ix.terms(costs)
    for i, row in enumerate(effects):
        bits = [k for k in range(5) if i >> k & 1]
        for y in range(4):
            assert row[y] == sum(
                (-1) ** (len(bits) - j) * int(costs[sum(1 << b for b in active), y])
                for j in range(len(bits) + 1)
                for active in combinations(bits, j)
            )
    assert np.array_equal(ix.combine(effects, 5), costs)


def test_committed_training_outcomes():
    v = study.view
    info, fixed = v.roster()
    training = v.study.sweep.verify_file(v.TRAINING, study.TRAINING)
    v.endpoints(training, info, fixed)
    words = info["subsets"]
    for i in range(5):
        assert training["subsets"][words[1 << i]]["worst_ticks"] > fixed["1"]["cost"]
        assert training["subsets"][words[31 ^ (1 << i)]]["worst_ticks"] > fixed["16"]["cost"]
    first = v.study.sweep.verify_file(study.FIRST, study.digest(study.FIRST))
    assert first["algorithm"] == study.digest(study.Path(ix.__file__))
    calculated = [training["subsets"][w]["worst_ticks"] for w in words]
    assert first["result"]["paths"] == ix.paths(calculated, 5)
    assert first["result"]["measured"] == fixed["16"]["cost"] - fixed["1"]["cost"]
    assert first["words"] == words


@pytest.mark.skipif(not study.SECOND.exists(), reason="Waiting on second rotation grid")
def test_test_set_replay():
    study.check(None, study.digest(study.scores.REPORT), True)
