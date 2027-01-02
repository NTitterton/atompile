"""Budget, assignment and regret controls for the fixed set of drawings."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import partner_scores as g
from atompile.fetch import digest

q = g.q


def choices():
    return {
        role: {
            k: dict(
                budgets={
                    str(b): dict(winners=[[0] * g.N for _ in range(16 // b)]) for b in q.BUDGETS
                }
            )
            for k in q.ARMS
        }
        for role in q.p.ROLES
    }


def test_interval():
    cfg = q.settings()["primary"]
    forms = g.s.fresh(digest(g.s.PLAN))
    delta = np.full(g.N, g.FULL // 4, dtype=np.int64)
    w = g.interval(forms, delta, cfg)
    assert w["benefit"] and w["interval"] == [0.25, 0.25]
    delta[1::2] *= -1
    z = g.interval(forms, delta, cfg)
    assert z["mean"] == 0 and z["higher"] == 240 and z["lower"] == 240
    assert z["interval"][0] < 0 < z["interval"][1]
    delta[0] = np.iinfo(np.int64).min
    with pytest.raises(ValueError):
        g.interval(forms, delta, cfg)


def test_costs():
    ledger = choices()
    data = np.zeros((g.N, 16, 16), np.int64)
    data[:, 1] = q.p.DIVISOR
    passes = np.zeros((g.N, 16), np.int64)
    passes[:, 1] = 128
    league = ledger["designer"]["league"]["budgets"]
    league["16"]["winners"][0] = [1] * 480
    league["1"]["winners"][2] = [1] * 480
    league["4"]["winners"][3] = [1] * 480
    teams, delta = g.analyze(ledger, data, passes)
    assert np.all(delta == 15 * g.UNIT)
    result = teams["league"]
    assert result["increase"] == 15 / 16 and result["additional_starts"] == 120 * g.N
    assert result["by_cost"]["4"]["mean"] == 0.25
    assert result["by_cost"]["4"]["expected_robust"] == g.N * 32
    assert not teams["fixed"]["increase"] and not teams["fixed"]["by_cost"]["16"]["exposed"]


def test_same_target_and_invalid_coverage():
    ledger = choices()
    data = np.zeros((g.N, 16, 16), np.int64)
    data[:, 1, 5] = q.p.DIVISOR
    counts = np.full((g.N, 16), 128, np.int64)
    for role in q.p.ROLES:
        ledger[role]["fixed"]["budgets"]["16"]["winners"][0] = [
            5 if role == "inspector" else 1
        ] * g.N
    teams, delta = g.analyze(ledger, data, counts)
    assert not delta.any()
    assert teams["fixed"]["by_cost"]["16"]["exposed"] == 1
    assert teams["league"]["by_cost"]["16"]["exposed"] == 0
    with pytest.raises(ValueError):
        g.analyze(ledger, data, counts * 0)
    corrupt = deepcopy(ledger)
    corrupt["designer"]["league"]["budgets"]["8"]["winners"].pop()
    with pytest.raises(ValueError):
        g.analyze(corrupt, data, counts)
    ledger["designer"]["base"]["budgets"]["1"]["winners"][0][0] = 16
    with pytest.raises(ValueError):
        g.analyze(ledger, data, counts)


def test_measured():
    if not q.SCORES.exists():
        pytest.skip("Conditional on a successful compact readout")
    report = q.d.read(q.SCORES, digest(q.SCORES))
    assert report == g.grade(report["choices"], report["control"])
