"""Check readout order, extraction, changing the prompts and preserving both steps."""

import numpy as np
import pytest

from atompile import preserve_replay as r

a = r.a


def test_readout(monkeypatch):
    monkeypatch.setattr(a, "N", 2)
    words = ["1032101131332213", "0123212112012302"]
    y = [a.s.Outcome(i, 0, "f" * 64) for i in range(2)]
    requests = [a.request(i, w, y[i]) for i, w in enumerate(words)]
    scores = {k: [0.25] * a.network.dims(k) for k in a.SCORES}
    fixed = {k: [0.5] * (72 if k == "base" else 64) for k in a.FIXED}

    def rows(db, name, case):
        if name == "requests":
            yield from requests
        else:
            values = fixed if case == "fixed" else scores
            for i, w in enumerate(words):
                for player, raw in values.items():
                    yield a.prediction(case, i, w, player, raw)

    monkeypatch.setattr(a.joined, "rows", rows)
    assert a.readout(None, 1, case="shifted") == dict(
        prompt=a.g.prompt(words[1], y[0]), logits=scores
    )
    assert a.readout(None, 0, case="explicit")["prompt"] == requests[0]["explicit"]
    assert a.readout(None, 0, case="fixed") == dict(prompt=requests[0]["prompt"], logits=fixed)
    scores["base"].pop()
    with pytest.raises(ValueError):
        a.readout(None)


def test_read_leaks(monkeypatch):
    monkeypatch.setattr(a.network, "WIDTH", 2)
    monkeypatch.setattr(a.network, "CHUNKS", 1)
    prep = a.network.pack
    monkeypatch.setattr(a.network, "pack", lambda x, n=2: prep(x, n))
    words = ["1032101131332213", "0123212112012302"]
    inputs = [a.g.prompt(w, a.s.Outcome(i, 0, "b" * 64)) for i, w in enumerate(words)]
    scores = {k: np.zeros((2, a.network.dims(k)), np.float32) for k in a.SCORES}
    raw = a.network.pack(scores, 2)
    rows = [
        a.prediction("observed", i, w, k, z[i].tolist())
        for i, w in enumerate(words)
        for k, z in scores.items()
    ]
    monkeypatch.setattr(a.joined, "rows", lambda db, name, t: iter(rows))
    prefix = dict(plan=dict(prompts=a.g.stamp(inputs)), sha256="a" * 64)
    label = "observed-0"
    payload = {label: dict(group=label, raw=a.g.stamp(raw), prefix=prefix)}
    d = dict(choices=dict(runs=[payload, payload]), plan=dict(drafts=words))
    assert list(r.blocks(None, d, "observed", inputs)) == [raw]
    with pytest.raises(ValueError):
        list(r.blocks(None, d, "observed", inputs[::-1]))
    rows[-1]["logits"][0] = 1.0
    with pytest.raises(ValueError):
        list(r.blocks(None, d, "observed", inputs))
    rows.pop()
    with pytest.raises(ValueError):
        list(r.blocks(None, d, "observed", inputs))


def test_joint_counts():
    passes = [
        {
            k: dict(changed=1, tied=0, saturated=[2, 3, 4], seed_choices=[[1], [2], [3]])
            for k in r.network.ROLES
        }
        for i in range(2)
    ]
    result = r.counts(passes)["league"]
    assert result == dict(
        changed=2, tied=0, saturated=[4, 6, 8], seed_choices=[[1, 1], [2, 2], [3, 3]]
    )
    assert r.checks.common((1, 3), (1, 5))["wins"] == 0
    assert r.checks.common((1, 3), (1, 3))["wins"] == 1


def test_receipt_is_type_sensitive():
    r.same({"count": 1, "also": 2}, {"count": 1})
    for forged in (1.0, True, "1", None):
        with pytest.raises(ValueError):
            r.same({"count": forged}, {"count": 1})
    with pytest.raises(ValueError):
        r.same({}, {"missing": 2})
