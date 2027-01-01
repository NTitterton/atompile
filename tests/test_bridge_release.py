"""A short candidate menu must retain full ranking and weak-axis decisions."""

import numpy as np
import pytest

from atompile import bridge_duel as api
from atompile.fetch import digest

p, b, s = api.p, api.b, api.s


@pytest.fixture(scope="module")
def note():
    if not b.INTERACTIONS.is_file():
        pytest.skip("Await the pair interaction table")
    return b.locked(digest(b.INTERACTIONS))


def test_groups():
    a = api.batches(np.array([0, 1, 15, 16, 31, 1685]))
    assert [(j.start, j.stop) for j in a] == [(0, 16), (16, 32), (1680, 1696)]
    for v in [[16, 12], [0, 0], [1, 1686], [-1], [1.0]]:
        with pytest.raises(ValueError):
            api.batches(np.array(v))


def test_limits(note):
    f = note["features"]
    d = api.example(note)
    ok = d["programs"]
    for bad in [
        {},
        dict(d, level=17),
        dict(d, programs=ok + ok),
        dict(d, programs=[]),
        dict(d, extra=True),
        dict(d, programs=[[True] + ok[0][1:]]),
    ]:
        with pytest.raises(ValueError):
            api.request(f, bad)
    for method, seed in [
        ("native", 1),
        ("unknown", None),
        ("fixed", 0),
        ("league", float(p.SEEDS[0])),
    ]:
        with pytest.raises(ValueError):
            api.required(method, seed)


@pytest.mark.parametrize("level", b.LEVELS)
def test_restricted_scores(note, level):
    menu = api.example(note, level)
    codes = api.request(note["features"], menu)
    rng = np.random.default_rng(709)
    samples = {
        k: rng.normal(size=(p.CONTEXTS, p.WIDTH)).astype(np.float32) for k in api.c.order(False)
    }
    weights = s.correction(api.c.paired(samples))
    f = note["features"]
    model = s.Model(
        f, b.arrays(note), p.pair_map(f), np.zeros(b.N, np.int64), np.zeros((p.ACTIVE, 4)), weights
    )
    scores, axes = s.policy(model, codes, attacks=True)
    for name in weights:
        phase, _, seed = name.partition("-")
        record = api.recorded(note, menu, phase, int(seed) if seed else None, samples)
        assert record["scores"] == scores[name].tolist()
        assert record["weak_axes"] == [b.AXES[i] for i in axes[name]]
        assert record["order"] == s.rank(scores[name]).tolist()
        assert record["choice"] == record["order"][0]
    menu["programs"].reverse()
    samples["base"].fill(0.0)
    record = api.recorded(note, menu, "native", None, samples)
    assert record["order"] == [3, 2, 1, 0]
    with pytest.raises(ValueError):
        api.choose(note, menu, "league", None, {})
