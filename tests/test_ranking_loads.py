"""Refuse partial ledgers and altered labels before computing any new verdicts."""

from copy import deepcopy

import numpy as np
import pytest

from nanollm.workshop import ranking_loads as v

c = v.c


@pytest.fixture(scope="module")
def example():
    train = v.k.read(v.a.FIT)
    obs = [c.game.observe(row) for row in v.k.load(v.MENUS)[:4]]
    n = len(obs)
    training = dict(protocol=v.k.PIN, menus=v.MENUS, ridge=train["ridge"], ordinal=[0.0] * 34)
    fields = dict(
        protocol=v.k.PIN,
        menus=v.MENUS,
        observations=v.k.q.fingerprint(obs),
        fit="example",
        source={},
    )
    data, runs, views, dup = {}, {}, {}, {}
    for name in c.VIEWS:
        raw = {}
        for key in c.PLAYERS:
            if name == "original":
                raw[key] = np.zeros(
                    (n, 14 if key == "base" else 8 if key in c.TESTERS else 6)
                ).tolist()
            else:
                raw[key] = c.compress(np.zeros((n, 6, 14)), key).tolist()
        data[name] = raw
        views[name] = c.describe(name, obs, raw)
        stats = (
            dict(mode=name, tokens=dict(rows=n, unique=n), microbatch=1)
            if name == "original"
            else dict(
                view=name,
                tokens=dict(
                    requests=6 * n,
                    unique=6 * n,
                    mapping=v.k.q.fingerprint([c.rank.ordering(o) for o in obs]),
                ),
                microbatch=6,
            )
        )
        runs[name] = dict(
            **fields,
            prefix=dict(plan=dict(**stats, observations=fields["observations"], final_batch=1)),
        )
        dup[name] = c.duplicates(obs, name)
    note = dict(
        **fields,
        version="ranking-inference-v1",
        views=views,
        runs=runs,
        duplicates=dup,
        payload=v.k.q.fingerprint(data),
        controls=c.controls(obs, training),
    )
    return training, obs, note, data


def test_assignment(example):
    v.assignment(*example)
    with pytest.raises(ValueError, match="Publish"):
        v.sealed("")


@pytest.mark.parametrize(
    "key", ["run", "control", "choice", "role", "tokens", "raw", "permutation", "duplicates"]
)
def test_changed(example, key):
    training, obs, doc, data = deepcopy(example)
    p = doc["runs"]["ranked"]["prefix"]["plan"]
    if key == "run":
        doc["runs"].pop("original")
    elif key == "control":
        doc["controls"]["net"][1] = -1
    elif key == "choice":
        doc["views"]["original"]["choices"]["base"][0] = 1
    elif key == "role":
        doc["views"]["plain"]["choices"].pop(c.TESTERS[0])
    elif key == "tokens":
        p["tokens"]["unique"] += 1
    elif key == "raw":
        data["ranked"]["base"][0][0][1] = 0.3
    elif key == "permutation":
        p["tokens"]["mapping"] = "unverified"
    elif key == "duplicates":
        doc["duplicates"]["plain"] = [[[1, 1], [2, 1]]]
    with pytest.raises(ValueError):
        v.assignment(training, obs, doc, data)


def test_solved_training_inputs():
    rows = v.a.menus("train")[:2]
    data = v.k.q.read(v.a.measurements("train"))[:2]
    doc = v.receipt("example", rows, data)
    assert doc["drawings"] == 14 and doc["loads"] == 224
    assert doc["extremes"]["work"] <= 1e-9
    data[0]["points"][2]["checks"]["equilibrium"] = 0.2
    with pytest.raises(ValueError):
        v.receipt("example", rows, data)
    with pytest.raises(ValueError):
        v.receipt("example", [rows[1], rows[1]], [data[1], data[1]])
