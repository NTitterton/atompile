"""Read every legal replacement and check the exact execution of the three-player pool."""

import copy
import json

import numpy as np
import pytest

from atompile import launch_choices as c
from nanollm.workshop import launch_players as p


def scores(n=1):
    return {k: np.zeros((n, c.raw.width(k)), dtype=np.float32) for k in c.PLAYERS}


def test_legal_replacements():
    words = ["0123" * 4, "3" * 16, "1" * 16, "0302023113032000"]
    idx = c.inputs(words)
    assert np.array_equal(p.r.columns(words), idx)
    z = scores(len(words))
    for t in range(48):
        z["base"].fill(-1)
        for i, w in enumerate(words):
            z["base"][i, idx[i, t]] = 1
            for j, d in enumerate(w):
                z["base"][i, j * 4 + int(d)] = 1000
        chosen, _ = c.decode(words, z)
        assert chosen["moves"]["base"] == [t] * len(words)
        assert all(x != t for x in chosen["moves"]["ensemble"])
    assert chosen["logits"] == len(words) * 672
    with pytest.raises(ValueError):
        c.inputs([])


def test_divergent_seeds():
    w = ["0" * 16]
    z = scores()
    idx = c.inputs(w)[0]
    z["base"][0, idx[9]] = 10
    z["base"][0, 66] = 10
    for j, seed in enumerate(c.SEEDS):
        k = c.a.label(seed, "league")
        z[k][0, idx[:3]] = [8, 0, 6] if j == 0 else [0, 8, 6]
        z[c.a.label(seed, "tester")][0, 5] = 9
    q, logp = c.decode(w, z)
    assert q["moves"]["base"] == [9]
    assert q["moves"][c.a.label(c.SEEDS[0], "league")] == [0]
    assert q["moves"][c.a.label(c.SEEDS[1], "league")] == [1]
    assert q["moves"]["ensemble"] == [2]
    assert all(line == [5] for line in q["conditions"].values())
    assert all(np.allclose(np.exp(x).sum(1), 1) for x in logp.values())
    assert q["ties"]["base"] == 0
    for v in [np.nan, np.inf]:
        z["base"][0, 0] = v
        with pytest.raises(ValueError):
            c.decode(w, z)


def test_frozen_hedges():
    panel = json.loads(p.io.PLAN.read_bytes())
    prior = c.game.prior(panel["train"], np.zeros((512, 48, 8), dtype=np.int64))
    doc = dict(table=prior, rules=p.io.PIN, plan=p.digest(p.io.PLAN))
    data = {k: z.tolist() for k, z in scores(c.N).items()}
    picks, _ = c.propose(panel, doc, data)
    note = dict(
        version="launch-picks-1",
        plan=doc["plan"],
        questions=c.N,
        rules=p.io.PIN,
        payload=c.game.stamp(data),
        picks=picks,
    )
    c.verify(note, panel, doc, data)
    assert all(line == [0] * c.N for line in picks["moves"].values())
    assert all(k == c.N for k in picks["ties"].values())
    assert picks["edited"]["table"][128] == "1" + "0" * 15
    picks["moves"]["table"][3] = False
    with pytest.raises(ValueError):
        c.verify(note, panel, doc, data)


def test_discrepancy():
    meta = dict(prefix=dict(sha256="a" * 64))
    old = (meta, {"a": [0.0]})
    new = copy.deepcopy(old)
    assert p.match(old, new) == old[1]
    new[0]["prefix"]["sha256"] = "b" * 64
    with pytest.raises(ValueError):
        p.match(old, new)
    with pytest.raises(ValueError):
        p.match(old, (meta, {"a": [-0.0]}))
    assert p.source()[p.__name__] == p.digest(p.Path(p.__file__))


def test_published_commitment():
    if not p.PICKS.exists():
        pytest.skip("Awaiting the two live model passes")
    note, (panel, training, _), logp = p.locked(p.digest(p.PICKS))
    assert note["picks"]["logits"] == 96768
    assert note["inputs"] == p.digest(p.io.OUT["inputs"])
    assert len(logp) == 13
    assert note["picks"]["moves"]["table"] == [
        c.game.suggest(training["table"], w) for w in c.batch(panel)
    ]
