"""Carry through the actual tester choice, including an unavailable initial start."""

import json

import numpy as np
import pytest

from atompile import inspection_checks as c
from atompile.fetch import digest


def test_joint_losses_are_at_the_same_opening():
    trials = {}
    for step in c.PANELS:
        before = np.ones((2, 48), bool)
        after = np.zeros((2, 48), bool)
        if step == "5fs":
            before[0, :3] = False
            after[0, 3] = True
        else:
            after[1, :4] = True
        trials[step] = {k: (before, after) for k in c.p.DETAIL}
    results, hits = c.evaluate(trials)
    for key in c.p.DETAIL:
        assert results["5fs"]["testers"][key]["count"] == 92
        assert results["1.25fs"]["testers"][key]["count"] == 92
        assert results["both"]["testers"][key]["count"] == 88
        assert results["both"]["testers"][key]["n"] == 96
        assert results["both"]["testers"][key]["unavailable"] == 3
        assert not hits["both"][key][:, :4].any()
        assert hits["both"][key][:, 4:].all()


def test_deduplicate_only_equivalent_requests():
    rows = [c.p.game.edits(w) for w in c.FIRST]
    a = np.zeros((2, 48), np.int64)
    votes = {key: a.copy() for key in c.p.DETAIL}
    assert len(c.selected(rows, votes)) == 98
    votes["league"][0, 0] = 127
    jobs = c.selected(rows, votes)
    assert len(jobs) == 100
    assert (rows[0][0], 127) in jobs and (rows[0][1], 127) in jobs
    assert (rows[0][2], 127) not in jobs
    status = {k: (k != (rows[0][1], 127)) for k in jobs}
    before, after = c.observed(rows, votes, status)["league"]
    assert before.all() and (after == 0).sum() == 1 and not after[0, 0]


def test_agreement_on_all_physical_probes():
    rows = [c.p.game.edits(w) for w in c.FIRST]
    votes = {k: np.full((2, 48), 19, np.int64) for k in c.p.DETAIL}

    def onset(n):
        return c.p.screen.Outcome(n, n, "0" * 64)

    ref = {w: (onset(1 << 19), onset(1 << 19)) for group in rows for w in group}
    status = {k: True for k in c.selected(rows, votes)}
    direct = {step: status.copy() for step in c.PANELS}
    for k in c.PANELS:
        direct[k][rows[0][1], 19] = False
    comparison = c.measured(rows, votes, ref, direct)
    assert comparison["disagreements"] == {"5fs": 1, "1.25fs": 1}
    assert comparison["measured"]["both"]["testers"]["league"]["count"] == 1
    assert comparison["comparisons"]["both"]["league"]["a_only"] == 1


@pytest.mark.parametrize("name", ["steps", "direct"])
def test_physical_receipt_when_available(name):
    path = c.p.REPORT.with_name("inspection-" + name + ".json")
    if not path.is_file():
        pytest.skip("Await shorter launch trials")
    doc = json.loads(path.read_bytes())
    assert doc["protocol"] == c.p.PIN and doc["submissions"] == digest(c.p.PICKS)
    assert doc["archive"] == digest(path.with_name(path.name + ".gz"))
    assert doc["recorded"] == doc["repeated"]
    if name == "steps":
        assert doc["recorded"] == 32 * 49 * 128 * 2
        assert doc["results"]["scores"]["both"]["primary"]["n"] == 32 * 48
    else:
        assert doc["recorded"] == 2 * doc["starts"]
        assert doc["results"]["measured"]["both"]["primary"]["n"] == 96
