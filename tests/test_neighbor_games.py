"""Validate physical actions, fallback accounting, tester payoff and split numbering."""

from dataclasses import replace

import numpy as np
import pytest

from atompile import neighbor_games as g


def test_bounds():
    assert g.N == 512 and g.OFFSET == 656
    assert g.number(511) == 1167
    for i in (True, 1.0, -1, 512):
        with pytest.raises(ValueError):
            g.number(i)
    for n, f in ((7, 1024), (17, 1024), (12, 1023), (12, 2049), (12, 1100.0)):
        with pytest.raises(ValueError):
            g.sizes(n, f)
    counts = g.sizes(11, 1380)
    assert counts["requests"] == dict(test=512)
    assert counts["trials"] == dict(test=25088)
    assert counts["excluded"] == dict(search=6656, balance=17619)
    assert counts["decisions"] == dict(observed=24576, swapped=24576)
    assert counts["launches"] == dict(direct=2816)


def test_changed_starts():
    x, y, z = [g.s.Outcome(v, 0, "d" * 64) for v in (3, 14, 8)]
    job = g.Game(0, "0123" * 4, tuple([x, y, z] + [x] * 46))
    assert job.task["id"] == 656 and job.task["initial"] == 2
    hit, miss, tie = [job.play(i) for i in range(3)]
    assert hit["gained_codes"] == [2, 3] and hit["lost_codes"] == [0]
    assert hit["gain"] == 1 and hit["installed"] == "1" + job.draft[1:]
    assert hit["accepted"] and not miss["accepted"] and not tie["accepted"]
    assert miss["gain"] == 0 and miss["change"] == -1
    assert miss["installed"] == tie["installed"] == job.draft
    payoff = job.payoff()
    assert payoff.shape == (48, 8)
    assert np.array_equal(payoff[0], np.array([1, 2, 3, 3, 2, 2, 2, 2]) / 8)
    assert not np.any(payoff[1:])
    for v in (True, -1, 48, None):
        with pytest.raises(ValueError):
            job.play(v)
    with pytest.raises(ValueError):
        replace(job, index=512).play(0)
    with pytest.raises(ValueError):
        g.submit(None, [0] * 511)
    with pytest.raises(ValueError):
        g.submit(None, [False] + [0] * 511)


def test_decision_types():
    word = "0213" * 4
    tester = g.m.TESTERS[0]
    actions = {"neighbors": [2], tester: [3], "base": [42]}
    answer = g.decision(0, word, tester, actions, [0.0] * 8)
    assert answer["tester"] and answer["choice"] == 3
    assert all(answer[key] is None for key in ("word", "tooth", "cut"))
    estimate = g.decision(0, word, "neighbors", actions, None)
    assert estimate["cut"] == 3 and estimate["word"][0] == "3" and estimate["logits"] is None
    for name, values in (
        ("base", [0.0] * 64),
        (tester, None),
        ("neighbors", [0.0] * 64),
        ("other", None),
    ):
        with pytest.raises(ValueError):
            g.decision(0, word, name, actions, values)
