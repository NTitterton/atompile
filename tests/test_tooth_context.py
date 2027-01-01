"""Circular positions, both substitution directions, scoring and held-out checks."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile import tooth_context as m
from scripts.workshop import tooth_context as run

p, r, c = m.p, m.r, m.c


def example():
    words = ["0" * 15 + "2", "01" + "0" * 13 + "3", "1000000000000000"]
    states = np.ones((len(words), 49, 128), np.uint8)
    states[:, :, 7] = 0
    states[0, 1, 0] = 0
    states[0, 1, 7] = 2
    states[1, 1, 2] = 0
    states[1, 0, 2] = 2
    return words, states


def test_pilot():
    cfg = m.settings()
    assert cfg["panel"] == m.digest(p.PLAN) and cfg["initial"] == m.digest(p.INIT)
    assert cfg["training"] == m.digest(p.DEV)
    receipt = json.loads(run.PILOT.read_bytes())
    assert receipt["source"] == m.digest(Path(m.__file__)) and receipt["reader"] == c.source()
    assert receipt["offsets"][2][4:7] == [168, 415, 120] and sum(receipt["offsets"][2]) == 703
    assert receipt["reference"] == dict(none=48837, ridge=51178)
    assert receipt["pilot"]["adjacent"]["methods"]["8"] == dict(none=51747, ridge=53291)
    assert receipt["possible"] == 95775 and receipt["edits"] == 98304
    assert all(set(v["methods"]) == {"8", "32", "128"} for v in receipt["pilot"].values())


def test_boundary_and_shape():
    words, states = example()
    pairs = m.patterns(words, "adjacent")
    assert list(pairs[:, 0]) == [2, 7, 0]
    assert list(pairs[:, -1]) == [0, 0, 4]
    assert np.array_equal(pairs[:, 0], pairs[:, 2])
    for k in ("left", "right", "adjacent", "second", "third"):
        assert np.all(m.patterns(words, k) < 4 ** len(m.SCOPE[k]))
    with pytest.raises(ValueError):
        m.patterns(words, "center")
    assert m.historical_offsets(states)[0][0] == 1


def test_both_ends():
    words, states = example()
    base = r.estimate(words, states)
    t = m.fit(words, states, base, "adjacent")
    independent = m.fit(words, states, base, "adjacent", reverse=True)
    assert np.array_equal(t.switches, independent.switches)
    assert np.array_equal(t.exposure, independent.exposure)
    assert t.exposure[1, 2, 1, 0] == t.switches[1, 2, 1, 0] == 1
    assert t.exposure[4, 2, 0, 0] == t.switches[4, 2, 0, 0] == 1
    assert t.switches[4, 2, 2, 7] == 1
    assert t.switches[1, 7, 2, 2] == 1
    with pytest.raises(ValueError, match="pooling"):
        t.exposure[1, 2, 1, 0] += 1
        t.validate(base)


def test_unseen_pair_uses_margin_table():
    words, states = example()
    base = r.estimate(words, states)
    t = m.fit(words, states, base, "adjacent")
    queries = [words[0], "0" * 15 + "1"]
    seen = states[:2, 0]
    prior = np.full((2, 48, 128), 0.25)
    result = t.risks(queries, seen, prior, 8)
    assert result[0, 0, 0] == pytest.approx(3 / 9)
    assert result[1, 0, 0] == 0.25
    assert (result[:, :, 7] == 0).all()
    for x in (0, True, 4, 8.0):
        with pytest.raises(ValueError):
            t.risks(queries, seen, prior, x)
    with pytest.raises(ValueError):
        t.risks(queries, seen, np.full_like(prior, np.nan), 8)


def test_frozen_network_is_the_same_when_given_the_same_table():
    words, states = example()
    obs = states[:, 0]
    generator = np.random.default_rng(851)
    risk = generator.uniform(size=(len(words), m.D, m.T))
    raw = {
        k: generator.standard_normal(size=(len(words), width), dtype=np.float32)
        for k, width in c.WIDTH.items()
    }
    wanted = c.trained("tester", raw, obs, r.quantize(np.log(np.maximum(p.FLOOR, risk))))["league"]
    assert np.array_equal(m.neural(raw, obs, risk), wanted)
    assert not (wanted == 7).any()


def test_start_must_pass_originally():
    n = p.EVAL
    seen = np.ones((n, 128), np.uint8)
    seen[0, 0] = 0
    votes = {k: np.ones((n, 48), np.int64) for k in m.NAMES}
    m.check(votes, seen)
    for k in (-1, 128, 0):
        votes["adjacent"][0, 22] = k
        with pytest.raises(ValueError):
            m.check(votes, seen)
    with pytest.raises(ValueError):
        m.check({}, seen)


def test_retains_misses_and_ties():
    n = run.refine.N
    h = {k: np.zeros((n, 48), bool) for k in m.NAMES}
    h["adjacent-ridge"][0, :3] = True
    h["ridge"][1, 0] = True
    d = run.compare(h)
    assert d["counts"]["league"]["n"] == n * 48
    summary = d["tests"]["adjacent-ridge-minus-ridge"]
    assert summary["drafts"] == {"a": 1, "b": 1, "tie": 30}
    assert summary["difference"] == pytest.approx(2 / 1536)
    assert "interval" not in d
