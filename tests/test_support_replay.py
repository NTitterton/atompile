"""Recover the static and learned repair policies without looking up a local source tree."""

import inspect
import json

import numpy as np
import pytest

from atompile import support_replay as t


def example(n):
    return [
        dict(
            id=f"train-{i // 2:03d}-{i % 2}",
            removed=[0, 1, 4, 7, 9],
            menu=[0, 7, 14, 28],
            inputs=dict(
                cuts=[[v, j * 33, 25, -3, 66] for j, v in enumerate((8, 8, 8, 4, 4))],
                fills=[[8, u, 49, -5, 21 + j * 11] for j, u in enumerate((85, 15, 96, 35))],
                twists_udeg=[26735] * 8,
            ),
        )
        for i in range(n)
    ]


def test_permutations(monkeypatch):
    train, test = example(8), example(4)
    rng = np.random.default_rng(912)
    labels = [dict(id=row["id"], margins=rng.integers(-21, 50, (4, 4)).tolist()) for row in train]
    cases = dict(train=train, test=test, labels=labels)
    raw = {
        "0": t.g.pack(
            {k: rng.normal(size=(16, 20)).astype(np.float32) for k in t.g.order(False)}, 16
        )
    }
    original = t.g.summary(cases, raw)
    strength = t.p.settings()["ridge"]

    def forbidden():
        raise AssertionError("Should run without access to a local checkout")

    monkeypatch.setattr(t.p, "settings", forbidden)
    rebuilt = t.votes(cases, raw, strength)
    assert original == rebuilt
    assert len(rebuilt["restoration"]) == 16
    assert len(rebuilt["diameter"]) == 15
    for role, items in t.m.decisions(rebuilt):
        assert len(items) == (64 if role == "repair" else 60)
        assert all(len(r["choices"]) == (1 if role == "repair" else 4) for r in items)


def test_receipt_rejected():
    with pytest.raises(ValueError):
        t.require({}, {})


def test_required_fixture():
    assert len(inspect.signature(t.r.cut.service.evaluate).parameters) == 5
    assert json.loads(t.m.recipe.PLAN.read_bytes())["parent"] == t.m.recipe.load()["parent"]
