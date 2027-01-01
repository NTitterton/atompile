"""A repair has to earn every old pass, plus a particular new one."""

import json

import numpy as np
import pytest

from atompile import repair_budget as g
from atompile.fetch import digest


def fixture(n=1, k=100):
    ok = np.zeros((n, 128), bool)
    ok[:, :k] = True
    measurements = np.broadcast_to(ok[:, None, :], (n, 48, 128)).copy()
    edits = np.tile(np.arange(48, dtype=np.uint8), (n, 1))
    probes = np.tile(np.arange(128, dtype=np.uint8), (n, 48, 1))
    where = np.full((n, 48), 4, dtype=np.uint8)
    return edits, probes, ok, measurements, where


def test_a_gain_and_a_lost_pass_cannot_offset_each_other():
    e, r, s, a, k = fixture()
    a[0, 0, 100] = True
    a[0, 0, 18] = False
    a[0, 1, 101] = True
    tape, summary = g.trace(e, r, s, a, k)
    assert summary.tolist() == [[122, 1, 101, 2]]
    assert np.array_equal(g.audit(tape, s, a), summary)
    t = g.visit(s, a, r, k)
    assert t.cost[0, :3].tolist() == [20, 102, 32]
    assert t.strict[0, :3].tolist() == [False, True, False]
    assert np.array_equal(g.outcome(e, t), summary)
    for budget in (1, 4, 5, 6, 20, 21, 121, 122):
        track, stop = g.trace(e, r, s, a, k, budget)
        assert np.array_equal(g.audit(track, s, a), stop)
        assert bool(stop[0, 1] == 1) == (budget == 122)


def test_the_last_observation_can_complete_the_repair():
    for split in (0, 1, 99, 100):
        e, r, s, a, k = fixture()
        k[:] = split
        a[0, 0, 127] = True
        tape, summary = g.trace(e, r, s, a, k)
        assert summary.tolist() == [[128, 0, 127, 1]]
        assert np.array_equal(g.audit(tape, s, a), summary)
        _, shorter = g.trace(e, r, s, a, k, 127)
        assert shorter.tolist() == [[127, -1, -1, 1]]


def test_no_work_on_a_perfect_starting_gear():
    e, r, s, a, k = fixture(k=128)
    tape, paid = g.trace(e, r, s, a, k)
    assert paid.tolist() == [[0, -1, -1, 0]] and np.all(tape == g.EMPTY)
    assert g.visit(s, a, r, k).cost.max() == 0
    assert np.array_equal(g.audit(tape, s, a), paid)


@pytest.mark.parametrize(
    "alteration",
    [
        "duplicate",
        "bad-answer",
        "skip",
        "short",
        "padding",
        "overspend",
        "premature",
        "second-gain",
    ],
)
def test_reject_incomplete_or_invented_evidence(alteration):
    e, r, s, a, k = fixture()
    a[0, 0, 100] = True
    tape, paid = g.trace(e, r, s, a, k)
    assert paid[0, 0] == 101
    if alteration == "duplicate":
        tape[0, 2] = tape[0, 1]
    elif alteration == "bad-answer":
        tape[0, 0] ^= 1
    elif alteration == "skip":
        tape[0, 0] = g.EMPTY
    elif alteration == "short":
        tape[0, 99:] = g.EMPTY
    elif alteration == "padding":
        tape[0, -1] = 1
    elif alteration == "overspend":
        tape[0, 101] = 257
    elif alteration == "premature":
        tape[0, 5] += 256
    else:
        tape[0, 5] = 202
    with pytest.raises(ValueError):
        g.audit(tape, s, a)


@pytest.mark.parametrize("limit", [1, 7, 31, 103, 128, 256, 6144])
def test_closed_form_matches_blind_caller(limit):
    rng = np.random.default_rng(1907)
    n = 33
    ok = rng.random((n, 128)) > 0.23
    outcomes = np.logical_xor(
        ok[:, None, :], rng.random((n, 48, 128)) < rng.uniform(0.001, 0.1, (n, 48, 1))
    )
    design = g.rules.ranking(rng.normal(size=(n, 48)))
    masks = outcomes.shape
    probes = g.rules.inspect(ok, rng.normal(size=masks), rng.normal(size=masks))
    initial = g.rules.timing(ok, rng.random(masks) * ok[:, None], rng.random(masks) * ~ok[:, None])
    for timing in g.TIMING:
        at = g.placement(ok, initial, timing)
        t = g.visit(ok, outcomes, probes, at)
        full = g.outcome(design, t)
        tape, paid = g.trace(design, probes, ok, outcomes, at, limit)
        assert np.array_equal(g.audit(tape, ok, outcomes), paid)
        g.verify_prefix(full, paid, limit)
        if limit == 6144:
            assert np.array_equal(full, paid)


def test_different_recovery_or_loss_is_not_confirmation():
    q = np.array([[102, 1, 80, 1], [109, 8, 92, 1], [120, 1, 80, 3], [128, -1, -1, 3]])
    a = np.zeros((4, 49, 128), bool)
    a[:, :, :50] = True
    a[:, 2, 80] = True
    a[1, 9, 92] = True
    b = a.copy()
    b[1, 9, 92] = False
    b[1, 9, 93] = True
    b[2, 2, 11] = False
    result = g.recheck(q, {"5fs": a, "1.25fs": b})
    assert result["coarse"] == [0, 1, 2] and result["confirmed"] == [0]
    assert result["by_step"]["1.25fs"] == dict(strict=2, confirmed=1)
    assert result["cases"][-1]["by_step"]["1.25fs"]["losses"] == [11]


def test_published_summary():
    if not g.OUT.exists():
        pytest.skip("Awaiting the repair budget report")
    report = json.loads(g.OUT.read_bytes())
    assert digest(g.RAW) == report["archive"] and digest(g.rules.PLAN) == report["orders"]
    assert report["drafts"] == 2048 and report["opportunities"] == 1052
    for r in report["teams"].values():
        assert r["single"] + r["additional"] == r["verified"] <= r["ever"] == 1052
        for key in g.TIMING:
            curve = [r["timing"][key][str(b)] for b in g.rules.BUDGETS]
            assert curve == sorted(curve) and curve[-1] == 1052
    if g.STEPS.exists():
        finer = json.loads(g.STEPS.read_bytes())
        assert digest(g.OUT) == finer["coarse"] and digest(g.FINE) == finer["fine"]
        for v in finer["teams"].values():
            assert set(v["confirmed"]) <= set(v["coarse"]) <= set(range(32))
