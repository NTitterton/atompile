"""Recover ranked edits and forces from complete, matched model submissions."""

import numpy as np
import pytest

from atompile import one_tooth_actions as a

g, q = a.g, a.q


def feedback(k):
    terms = np.zeros((8, 16, 256), dtype=np.int64)
    terms[:, :k] = np.where(q.c.LETTERS[:, 0] == 1, 0, 10_000)
    return q.Feedback.measure("0" * 16, terms, 2)


def submissions(n):
    return {k: np.zeros((n, a.pc.width(k.split("/")[1])), dtype=np.float32) for k in a.PLAYERS}


def test_overlap_and_repair():
    probes = [feedback(i) for i in range(5)]
    raw = submissions(5)
    name = "plain/" + a.a.DESIGNERS[1]
    test = "guided/" + a.a.TESTERS[2]
    raw[name][:, 7] = 1
    raw[test][:, 6] = 3
    picks, probs = a.decode(raw, probes, set(), [0, 1, 2, 3, 4])
    assert picks["overlap"] == [49, 4, 2, 0, 0]
    assert picks["visible"]["keep"] == 2
    assert picks["visible"]["nearest"] <= 3
    assert picks["testers"][test] == [6] * 5
    assert np.allclose(probs[test].sum(1), 1)
    assert picks["actions"][name] == [6] * 5
    assert picks["actions"]["guided/base"] == picks["actions"]["additive"]
    assert picks["designs"][name][0] == "03" + "0" * 14
    assert len(picks["designs"]) == 23
    assert len(picks["testers"]) == 6


def test_subtract_frozen_scores_before_scoring():
    base = submissions(1)
    key = "plain/" + a.a.DESIGNERS[1]
    for label in ("plain/base", "guided/base", key):
        base[label][:, 1] = 8
    base[key][:, 63] = 1
    picks, _ = a.decode(base, [feedback(5)], set(), [1])
    assert picks["actions"][key] == [48]
    assert picks["actions"]["plain/base"] == [0]
    base["guided/base"][:, 1] = 9
    with pytest.raises(ValueError, match="unmodified"):
        a.decode(base, [feedback(5)], set(), [1])


@pytest.mark.parametrize("value", [0.25, False, 49, -1])
def test_invalid_candidate(value):
    with pytest.raises(ValueError):
        a.decode(submissions(1), [feedback(7)], set(), [value])


def test_bad_scores():
    raw = submissions(1)
    raw["plain/base"][0, 0] = np.nan
    with pytest.raises(ValueError):
        a.decode(raw, [feedback(1)], set(), [1])
    del raw["guided/base"]
    with pytest.raises(ValueError):
        a.decode(raw, [feedback(1)], set(), [1])


def test_saved_submissions():
    from nanollm.workshop import one_tooth_players as p

    if not p.PICKS.exists():
        pytest.skip("Awaiting matched predictions")
    note, probs, obs = p.locked(p.digest(p.PICKS), p.digest(p.b.OBS))
    assert len(probs) == 6 and len(obs) == 480
    assert note["picks"]["logits"] == 480 * (72 + 64 * 9 + 8 * 3) * 2
