"""Protected launches, transitions in either direction, and the registered study."""

import json

import numpy as np
import pytest

from atompile import protected_starts as p


def test_protect_each_start():
    assert p.compare(0, 3) == dict(wins=1, protected=2, net=2, recovered=2, broken=0)
    assert p.compare(1, 1)["wins"] == 0
    assert p.compare(1, 6) == dict(wins=0, protected=0, net=1, recovered=2, broken=1)
    assert p.compare(6, 7)["protected"] == 1
    assert p.compare(p.s.ALL, 0)["net"] == -128
    for item in (True, -1, 1 << 128, np.int64(3), 1.0):
        with pytest.raises(ValueError):
            p.compare(item, 1)
        with pytest.raises(ValueError):
            p.compare(1, item)


def test_reward_by_condition():
    b = np.zeros((1, 49, 128), dtype=bool)
    b[0, :, [0, 7, 15]] = True
    b[0, 1:3, 1:4] = True
    b[0, 2, 7] = False
    b[0, 3, [0, 15]] = False
    b[0, 4, [7, 15]] = False
    soft, raw = p.labels(b)
    assert soft[0, :5].tolist() == [6, 2, 0, 0, 0]
    assert raw[0, 0].tolist() == [8] * 8
    assert raw[0, 1].tolist() == [0] * 7 + [-4]
    assert raw[0, 2].tolist() == [-4] + [0] * 6 + [-4]
    assert raw[0, 3].tolist() == [0] * 7 + [-4]
    assert not raw[0, 4:].any()
    for bad in (b.astype(float), b[:, :48], b[:, :, :127], b[:0]):
        with pytest.raises(ValueError):
            p.labels(bad)


def test_teeth_and_opposite_directions():
    words = ["0123" * 4, "2" * 16, "3330001112220001"]
    forward, reverse = p.keys(words)
    for i, word in enumerate(words):
        for j, w in enumerate(p.g.edits(word)[1:]):
            a = j // 3
            assert forward[i, j] == 16 * a + 4 * int(word[a]) + int(w[a])
            assert reverse[i, j] == 16 * a + 4 * int(w[a]) + int(word[a])
    for empty in ([], ["w" * 16]):
        with pytest.raises(ValueError):
            p.keys(empty)


def test_invert_trajectory_and_condition_eligible_starts():
    # 0 -> 1 breaks start 0 and fixes 3. 1 -> 0 breaks 4 and fixes 6.
    words = ["0" * 16, "1" * 16]
    b = np.zeros((2, 49, 128), dtype=bool)
    b[0, 0, [0, 2]] = True
    b[0, 1, [2, 3]] = True
    b[1, 0, [2, 4]] = True
    b[1, 1, [2, 6]] = True
    stats = p.tabulate(words, b)
    assert p.Statistics.unpack(stats.pack()).pack() == stats.pack()
    loss, gain, turn = stats.rates(np.array([[1]]), np.array([[4]]))
    np.testing.assert_array_equal(loss[0, 0, :7], [0.25, 0, 0, 0, 0, 0, 0.25])
    np.testing.assert_array_equal(gain[0, 0, :7], [0, 0, 0, 0.2, 0.2, 0, 0])
    assert float(turn[0, 0]) == 2
    for key in ("passes", "lost", "count", "successes"):
        corrupt = stats.pack()
        corrupt[key][1] = -1
        with pytest.raises(ValueError):
            p.Statistics.unpack(corrupt)
    with pytest.raises(ValueError):
        p.tabulate(words[:1] * 2, b)
    with pytest.raises(ValueError):
        stats.rates(np.array([2 * 4]), np.array([2]))


def test_logs_and_bounds():
    words = [str(j) * 16 for j in range(4)]
    b = np.zeros((4, 49, 128), dtype=bool)
    b[0, 0, 0] = True
    b[0, 1, 1] = True
    b[1, 0, 1] = True
    b[1, 1, 0] = True
    stats = p.tabulate(words, b)
    masks = np.zeros((4, 128), dtype=bool)
    masks[0, 0] = True
    masks[1] = True
    z = np.full((4, 48), p.SCALE, dtype=np.int64)
    estimates = p.score_rows(stats, words, masks, z)
    hazard = np.log(0.6) + np.log(0.4)
    assert estimates["hazard"][0, 0] == round(hazard * p.SCALE)
    assert estimates["prior"][0, 0] == round((hazard + 0.15) * p.SCALE)
    assert estimates["turnover"][0, 0] == -2 * p.SCALE
    assert estimates["frequency"][0, 0] == 0
    assert estimates["hazard"][1, 0] == round((np.log(0.6) + np.log(0.001)) * p.SCALE)
    with pytest.raises(ValueError):
        p.score_rows(stats, words, masks, z / 1.0)


def test_custom_settings():
    assert p.settings()["population"] == 2048
    assert p.previous.ctr.m.SEEDS
    with pytest.raises(ValueError):
        p.out_of_fold([], [], None)


def test_disjoint_folds():
    # Freeze every held-out start, change every result for fold 3, and retest that fold.
    rng = np.random.default_rng(981231)
    b = rng.random((512, 49, 128)) < 0.8
    words = ["".join(map(str, row)) for row in rng.integers(0, 4, size=(512, 16))]
    z = np.zeros((512, 48), dtype=np.int64)
    first = p.out_of_fold(words, b, z)
    b[3::8, 1:] ^= True
    second = p.out_of_fold(words, b, z)
    for k in first:
        np.testing.assert_array_equal(first[k][3::8], second[k][3::8])
    assert (first["prior"][::8] != second["prior"][::8]).any()


@pytest.mark.skipif(not p.DEV.exists(), reason="Run the grouped training checks first")
def test_actual_game():
    doc, data = p.audit()
    assert doc == json.loads(p.DEV.read_bytes())
    assert (doc["wins"], doc["possible"], doc["maximum_protected"]) == (591, 267, 1134)
    assert doc["details"]["neighbors"]["wins"] == 36
    assert doc["details"]["neighbors"]["protected"] == 198
    assert set(doc["details"]) == set(p.RULES)
    assert sum(np.sum(np.array(row) == 6) for row in data["teacher"]) == 591
    assert (np.array(data["reward"]) == 8).sum() == 8 * 591
