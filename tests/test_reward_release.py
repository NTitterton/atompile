"""Recover the paired designers' cuts and keep custom inspectors separate."""

import numpy as np
import pytest

from atompile import reward_duel as api
from atompile.fetch import digest

c, r, p = api.c, api.r, api.p
W = "X00Y002311200000"


def test_batch_locations():
    for i in range(r.M):
        j, sl, ix = api.group(i)
        assert len(range(240)[sl]) == 16 and 240 * j + sl.start + ix == i
        assert ix == i % 16
    for i in (-1, 480, False, "2"):
        with pytest.raises(ValueError):
            api.group(i)


def test_published_roster():
    designers = set(c.PLAYERS) - {"base"}
    assert len(api.KEYS) == len(set(api.KEYS)) == 30
    assert designers == {k for k in api.KEYS if k.startswith("designer-")}
    assert set(api.required("base", None)) == {"base"}
    assert api.required("coarse_fixed", p.SEEDS[2], "inspector") == (
        "base",
        "inspector-coarse_fixed-27010173",
    )
    for role in p.ROLES:
        for name in r.LAYERS:
            assert len(api.required(name, None, role)) == 4
    for args in [
        ("league", None, "inspector"),
        ("base", p.SEEDS[0]),
        ("base", None, "inspector"),
        ("coarse", None),
        ("fine_league", 0),
        ("fine_fixed", True),
        ("league", None, "mixed"),
    ]:
        with pytest.raises(ValueError):
            api.required(*args)


@pytest.mark.parametrize("role", p.ROLES)
def test_greedy_after_pooling(role):
    names = api.required("fine_league", None, role)
    for j in range(16):
        base = np.linspace(0, 4, 32, dtype=np.float32)
        data = {k: base.copy() for k in names}
        data[names[1]][2 * j + 1] += 3.0
        data[names[2]][2 * j] -= 3.0
        data[names[3]][2 * ((j + 1) % 16) + 1] += 2.0
        choice = api.choose(W, "fine_league", None, data, role)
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
        api.choose(W, "fine_league", None, data, role)


def test_frozen_and_parents():
    raw = np.zeros(32, dtype=np.float32)
    raw[5] = 2
    assert api.choose(W, "base", None, dict(base=raw))["answer"] == "02"
    for key in api.PARENTS:
        selected = api.choose(W, key, None, {n: raw for n in api.required(key, None)})
        assert selected["answer"] == "00" and selected["probabilities"] == [10**12 // 16] * 16
        with pytest.raises(ValueError):
            api.check(selected, dict(policies={key: [[0] * 16]}), 0)
    for bad in (np.zeros(32), np.zeros(33, dtype=np.float32)):
        with pytest.raises(ValueError):
            api.choose(W, "base", None, dict(base=bad))


def test_real_published_readouts():
    if not c.REPORT.exists():
        pytest.skip("Awaiting the matched designer votes")
    doc = c.locked(digest(c.REPORT))
    inputs = p.d.read(c.TOKEN, doc["job"]["tokens"])
    raw = p.d.read(c.RAW, doc["raw"], c.paired.LIMIT, packed=True)
    values = c.paired.verify(doc["job"], inputs["groups"], c.PLAYERS, raw, doc["checks"])
    for i, word in enumerate(r.fresh(doc["job"]["questions"])):
        for policy in c.MODEL:
            choice = api.choose(
                word, policy, None, {k: values[k][i] for k in api.required(policy, None)}
            )
            api.check(choice, doc, i)
