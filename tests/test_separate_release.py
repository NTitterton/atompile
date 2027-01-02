"""Preserve the physical meaning of each marker across roles and presentations."""

import numpy as np
import pytest

from atompile import separate_duel as api
from atompile.fetch import digest

c, r, p = api.c, api.r, api.p
W = "X00Y002311200000"


def test_batch_locations():
    for slot, view in enumerate(r.VIEWS):
        for i in range(r.M):
            j, sl, ix = api.group(i, view)
            assert len(range(c.SIZE)[sl]) == 16 and c.SIZE * j + sl.start + ix == slot * r.M + i
            assert ix == i % 16
    for i in (-1, 480, False, "2"):
        with pytest.raises(ValueError):
            api.group(i)
    with pytest.raises(ValueError):
        api.group(0, "missing")


def test_complete_roster():
    assert set(api.KEYS) == set(c.PLAYERS) - {"base"} and len(api.KEYS) == 18
    used = set()
    for role in p.ROLES:
        assert api.required("base", None, role) == ("base",)
        for model in api.POLICIES[1:]:
            keys = api.required(model, None, role)
            assert len(keys) == 4
            for j, seed in enumerate(p.SEEDS):
                assert api.required(model, seed, role) == ("base", keys[j + 1])
                used.add(keys[j + 1])
    assert used == set(api.KEYS)
    for args in [
        ("mixed-league", None),
        ("base", p.SEEDS[1]),
        ("fixed", True),
        ("fixed", 0),
        ("league", None, "left"),
    ]:
        with pytest.raises(ValueError):
            api.required(*args)


@pytest.mark.parametrize("role", p.ROLES)
@pytest.mark.parametrize("view", r.VIEWS)
def test_agree_in_physical_coordinates(role, view):
    i = 318
    order = r.orders("test", view)[i][p.ROLES.index(role)]
    for policy in api.POLICIES:
        values = {k: np.zeros(32, np.float32) for k in api.required(policy, None, role)}
        for k, v in values.items():
            if k != "base" or policy == "base":
                v[2 * 11 + 1] = 4
        result = api.choose(W, policy, None, values, role, view=view, i=i)
        assert result["marker"] == 11 and result["physical"] == order[11]
        assert result["physical_probabilities"][order[11]] == max(result["probabilities"])
        if role == "designer":
            assert result["completed"] == api.d.complete(W, api.d.ACTIONS[order[11]])
        else:
            assert result["opening"] == order[11]
        filed = {"choices": {view: {role: {policy: [order[11]] * 480}}}}
        api.check(result, filed, i)
        with pytest.raises(ValueError):
            api.check(dict(result, physical=order[1]), filed, i)


def test_first_maximum_in_display_order():
    data = {"base": np.zeros(32, np.float32)}
    result = api.choose(W, "base", None, data)
    assert result["marker"] == 0
    assert result["physical"] == r.orders("test", "shuffled")[0][0][0]
    data["base"][0] = np.nan
    with pytest.raises(ValueError):
        api.choose(W, "base", None, data)


def test_real_published_readouts():
    if not c.REPORT.exists():
        pytest.skip("Awaiting the independent players' votes")
    doc = c.locked(digest(c.REPORT))
    inputs = p.d.read(r.TOKENS, doc["job"]["tokens"])
    raw = p.d.read(c.RAW, doc["raw"], c.LIMIT, packed=True)
    groups = [inputs["groups"]["test"][str(j)] for j in range(c.BLOCKS)]
    z = c.paired.verify(doc["job"], groups, c.PLAYERS, raw, doc["checks"])
    rows = r.fresh(doc["plan"])
    for i in (0, 15, 16, 239, 240, 479):
        for j, view in enumerate(r.VIEWS):
            for role in p.ROLES:
                for policy in api.POLICIES:
                    values = {k: z[k][j * r.M + i] for k in api.required(policy, None, role)}
                    choice = api.choose(rows[i], policy, None, values, role, view=view, i=i)
                    api.check(choice, doc, i)


@pytest.mark.parametrize("role", p.ROLES)
def test_move_whole_markers(role):
    values = {k: np.zeros(32, np.float32) for k in api.required("league", None, role)}
    for name, scores in values.items():
        if name != "base":
            scores[7] = 2.0
    for i in (0, 1, 239, 240, 478, 479):
        a = api.choose(W, "league", None, values, role, i=i)
        reverse = {k: s.reshape(16, 2)[::-1].reshape(-1) for k, s in values.items()}
        b = api.choose(W, "league", None, reverse, role, i=i, view="reversed")
        assert a["order"] == b["order"][::-1]
        assert a["marker"] == 3 and b["marker"] == 12
        assert a["physical_probabilities"] == b["physical_probabilities"]
        assert a["physical"] == b["physical"]
        assert a.get("completed") == b.get("completed")


def test_reversal_tie():
    data = {"base": np.zeros(32, np.float32)}
    a = api.choose(W, "base", None, data)
    b = api.choose(W, "base", None, data, view="reversed")
    assert a["marker"] == b["marker"] == 0
    assert a["physical"] != b["physical"]
    assert a["physical_probabilities"] == b["physical_probabilities"]
