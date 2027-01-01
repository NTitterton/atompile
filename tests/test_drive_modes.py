"""Start identity, arithmetic, matching and replay checks for the drive comparison."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from atompile import drive_modes as m
from atompile.fetch import digest


def result(mask, uniform=1):
    a = np.tile(np.array([4, 4, uniform], np.int64), (mask.bit_count(), 1))
    return m.t.score.Result((mask,) * 5, a, "b" * 64)


def test_driver_schedule():
    assert (
        m.settings()[str(m.p.TASKS)]
        == "9bcfc7ed62c7d9a0a2623472c4d3366e166bf4cb1ccb2a4fbf8b1a312a91aaa2"
    )
    assert tuple(product(range(16), m.MOTORS, m.STARTS)) == m.d.loads.CODE
    assert m.BINS["torque.cold_reverse"] == (7,)
    assert m.BINS["speed"] == (0, 1, 2, 3)


def test_zero_work_and_joint_mask():
    high = 1 << 127
    a = result(3 | high, 0)
    b = result(5 | high, 2)
    valid, x = m.evidence(a)
    assert not x.any()
    assert np.flatnonzero(valid).tolist() == [0, 1, 127]
    valid, x = m.evidence(a, b)
    assert np.flatnonzero(valid).tolist() == [0, 127]
    assert np.flatnonzero(x).tolist() == [0, 127]
    assert x.sum() == 1_000_000
    assert int(x.sum()) == m.t.score.dual(a, b)["credit"]


def test_usage():
    full = (1 << 128) - 1
    samples = [m.evidence(result(1 if i < 16 else full ^ (1 << (i - 16)))) for i in range(32)]
    valid, credit = m.arrays(samples, m.d.SCALE)
    opp = m.opportunity(valid, credit)
    assert opp["always"] == opp["never"] == 0
    assert opp["always_within"] == 113 and opp["never_within"] == 127
    assert opp["variable_within"] == 16 and opp["variable_range"] == [0, 16]
    with pytest.raises(ValueError):
        m.opportunity(valid[1:], credit[1:])


def test_scores_follow_starts():
    # Bit 127 belongs to opening 15, cold reverse torque. The credit is zero.
    rows = {"a": result(3, 2), "b": result(5, 3), "c": result(1 << 127, 0)}
    candidates = {
        "league": ["a", "c"],
        "supervised": ["b", "b"],
        "fixed": ["a", "c"],
        "local": ["b", "c"],
    }
    groups = m.summaries(candidates, lambda w: m.evidence(rows[w]), "20fs")
    all_rows = groups["all"]
    assert all_rows["cases"] == 256 and all_rows["divisor"] == 256_000_000
    assert groups["torque.cold_reverse"]["actors"]["league"]["robust"] == 1
    assert groups["torque"]["actors"]["league"]["credit"] == 0
    assert groups["speed.moving_forward"]["against"]["local"]["shared_change"] == -250000
    assert all_rows["against"]["supervised"] == dict(
        shared=1,
        gained=2,
        lost=3,
        neither=250,
        shared_change=-250000,
        gained_credit=500000,
        lost_credit=2250000,
        change=-2000000,
    )
    assert all_rows["against"]["fixed"]["change"] == 0
    assert all_rows["against"]["fixed"]["shared"] == 3
    ctrl = {
        k: dict(starts={name: data[name] for name in ("gained", "lost", "shared", "neither")})
        for k, data in all_rows["against"].items()
    }
    m.check(groups, all_rows["actors"], ctrl)
    ctrl["fixed"]["starts"]["gained"] += 1
    with pytest.raises(ValueError, match="paired start"):
        m.check(groups, all_rows["actors"], ctrl)
    ctrl["fixed"]["starts"]["gained"] -= 1
    groups["torque.cold_reverse"]["against"]["local"]["shared"] -= 1
    with pytest.raises(ValueError, match="decomposition"):
        m.check(groups, all_rows["actors"], ctrl)


def test_distinct_grids_same_slot():
    def entry(key):
        if key == "a":
            return m.evidence(result(3), result(5))
        return m.evidence(result(1, 2), result(6))

    players = {k: ["a" if k == "league" else "b"] for k in m.PLAYERS}
    groups = m.summaries(players, entry, "joint")
    assert groups["all"]["divisor"] == 256_000_000
    assert groups["speed.moving_forward"]["actors"]["league"]["mean"] == 0.25 / 16
    assert groups["all"]["against"]["local"]["gained"] == 1
    assert groups["all"]["against"]["local"]["change"] == 500000
    assert groups["all"]["actors"]["fixed"]["credit"] == 0
    assert groups["all"]["actors"]["fixed"]["robust"] == 0
    with pytest.raises(ValueError):
        m.summaries(players, entry, "any")
    players["fixed"] = []
    with pytest.raises(ValueError):
        m.summaries(players, entry, "joint")
    del players["supervised"]
    with pytest.raises(ValueError):
        m.summaries(players, entry, "joint")


@pytest.mark.parametrize("fault", ["mask", "value", "shape", "failure", "scale"])
def test_broken_measurement(fault):
    valid, credit = m.evidence(result(1))
    scale = m.d.SCALE
    if fault == "mask":
        valid = valid.astype(int)
    elif fault == "value":
        credit[0] = 1_000_001
    elif fault == "shape":
        valid = valid[:4]
        credit = credit[:4]
    elif fault == "failure":
        credit[-1] = 1
    else:
        scale = 1
    with pytest.raises(ValueError):
        m.arrays([(valid, credit)], scale)


def test_training_totals():
    if not m.PRACTICE.exists():
        pytest.skip("Awaiting the two-motor training table")
    doc = m.d.read(m.PRACTICE, digest(m.PRACTICE))
    assert doc["rules"] == m.PIN and doc["source"] == digest(Path(m.__file__))
    rows = doc["groups"]
    assert [rows[k]["robust"] for k in list(m.BINS)[:8]] == [
        491007,
        491496,
        478359,
        465111,
        102186,
        78402,
        70367,
        29240,
    ]
    assert rows["all"]["credit"] == 1311646744247 and rows["all"]["cases"] == 3932160
    assert rows["speed"]["variable_within"] == 2201
    assert rows["torque"]["variable_within"] == 74315
    assert rows["all"]["always"] == 22 and rows["all"]["never"] == 5


def test_recover_results():
    if not m.RESULT.exists():
        pytest.skip("Awaiting the two measured panels")
    doc = m.d.read(m.RESULT, digest(m.RESULT))
    assert m.d.encode(doc) == m.d.encode(m.describe(digest(m.p.RESULTS), digest(m.fine.RESULT)))
