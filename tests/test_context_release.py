"""Recover the paired designers' cuts and keep custom inspectors separate."""

import numpy as np
import pytest

from atompile import context_duel as api
from atompile.fetch import digest

c, r, p = api.c, api.m.r, api.p
W = "X00Y002311200000"


def test_batch_locations():
    for i in range(r.M):
        j, sl, ix = api.group(i)
        assert len(range(240)[sl]) == 16 and 240 * j + sl.start + ix == i
        assert ix == i % 16
    for i in (-1, 480, False, "2"):
        with pytest.raises(ValueError):
            api.group(i)


@pytest.mark.parametrize("role", p.ROLES)
def test_greedy_after_pooling(role):
    names = api.required("league", None, role)
    for j in range(16):
        base = np.linspace(0, 4, 32, dtype=np.float32)
        data = {k: base.copy() for k in names}
        data[names[1]][2 * j + 1] += 3.0
        data[names[2]][2 * j] -= 3.0
        data[names[3]][2 * ((j + 1) % 16) + 1] += 2.0
        choice = api.choose(W, "league", None, data, role)
        assert choice["marker"] == j
        if role == "designer":
            assert choice["answer"] == p.d.ACTIONS[j]
            assert choice["completed"] == p.d.complete(W, p.d.ACTIONS[j])
        else:
            assert choice["opening"] == j and "completed" not in choice
            with pytest.raises(ValueError):
                api.check(choice, {}, 0)
    data[names[1]][1] = np.inf
    with pytest.raises(ValueError):
        api.choose(W, "league", None, data, role)


def test_different_policies_and_views():
    assert api.required("base", None) == ("base",)
    assert api.required("fixed", p.SEEDS[0], "inspector") == ("base", "inspector-fixed-27010171")
    for args in (
        ("base", p.SEEDS[0]),
        ("league", True),
        ("league", None, "both"),
        ("base", None, "inspector"),
        ("other", None),
    ):
        with pytest.raises(ValueError):
            api.required(*args)
    data = {k: np.zeros(32, np.float32) for k in api.required("supervised", None)}
    choice = api.choose(W, "supervised", None, data, view="masked")
    assert choice["answer"] == "00" and choice["view"] == "masked"
    with pytest.raises(ValueError):
        api.choose(W, "supervised", None, data, view="hidden")
    filed = dict(
        policies={"masked_supervised": [choice["probabilities"]]},
        choices={"masked_supervised": ["00"]},
    )
    api.check(choice, filed, 0)
    filed["choices"]["masked_supervised"][0] = "01"
    with pytest.raises(ValueError):
        api.check(choice, filed, 0)


def test_published_context_decisions():
    if not c.REPORT.exists():
        pytest.skip("Awaiting both sets of context forecasts")
    doc = c.locked(digest(c.REPORT))
    inputs = p.d.read(api.o.TOKENS, doc["tokens"])
    raw = p.d.read(c.RAW, doc["raw"], c.paired.LIMIT, packed=True)
    rows = r.fresh(doc["questions"])
    for view in api.m.VIEWS:
        values = c.paired.verify(
            doc["jobs"][view],
            c.inputs(inputs, view, rows),
            c.PLAYERS,
            raw[view],
            doc["checks"][view],
        )
        for i, word in enumerate(rows):
            for policy in p.STAGES:
                choice = api.choose(
                    word,
                    policy,
                    None,
                    {k: values[k][i] for k in api.required(policy, None)},
                    view=view,
                )
                api.check(choice, doc, i)
