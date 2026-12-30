"""Require the constrained single-example decoder to match the batch policy."""

import importlib

import numpy as np
import pytest

pytest.importorskip("torch")
r = importlib.import_module("nanollm.workshop.pair_designer")


def test_trial_inference():
    probes = r.f.labels.feedback("test")
    p = probes[0]
    scores = {name: np.zeros(r.m.width(name), dtype=np.float32) for name in r.m.PLAYERS}
    seed = r.g.SEEDS[0]
    scores[r.a.label(seed, "league")][57] = 30
    scores[r.a.label(seed, "tester")][7] = 2
    plain = r.describe(r.q.TEST[0], p, "base", None, scores)
    learned = r.describe(r.q.TEST[0], p, "league", seed, scores)
    assert plain["decision"]["action"] == learned["decision"]["additive"]
    assert learned["decision"]["action"] == 57
    assert learned["decision"]["start"] == 2 and learned["decision"]["code"] == 13
    assert learned["decision"]["tester"]["index"] == 7
    assert plain["prompt"] == learned["prompt"]
    scores["base"][50] = np.nan
    with pytest.raises(ValueError):
        r.describe(r.q.TEST[0], p, "base", None, scores)


def test_new_query_and_original_batch():
    probes = r.f.labels.feedback("test")
    p = probes[327]
    req = r.q.TEST[327]
    group, k, micro = r.context(req, p, 327, probes)
    one, pos, m = r.context(req, p, None)
    assert k == 7 and micro == 4 and len(group) == 16
    assert one == [group[7]] and pos == 0 and m == 1
    with pytest.raises(ValueError):
        r.context(req, p, 328, probes)
    with pytest.raises(ValueError):
        r.context(req, p, None, probes)
    with pytest.raises(ValueError):
        r.validate(req, r.f.labels.feedback("train")[0])


def test_saved_examples():
    if not r.players.PICKS.is_file():
        pytest.skip("Waiting for trial proposals")
    picks = r.fit.read(r.players.PICKS)
    probes = r.f.labels.feedback("test")
    ratings = r.m.unpack(r.players.load())
    for i in (0, 41, 479):
        for policy in ("base", *r.a.ARMS[:3]):
            seed = None if policy == "base" else r.g.SEEDS[-1]
            r.recorded(picks, ratings, probes, policy, seed, i)
