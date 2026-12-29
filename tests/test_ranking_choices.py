"""Check actual scalar readouts, ties and both role mappings under relabelling."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from atompile import ranking_choices as c
from nanollm.workshop import ranking_fit as r


@pytest.fixture(scope="module")
def obs():
    return r.enc.observations("test", r.MENUS)


def dummy(n, original=False):
    rng = np.random.default_rng(123)
    outputs = {}
    for name in c.PLAYERS:
        v = rng.normal(size=(n, 6, 14)).astype(np.float32)
        if original:
            v = v[:, 0]
            outputs[name] = (
                v if name == "base" else v[:, 6:] if name in c.TESTERS else v[:, :6]
            ).tolist()
        else:
            outputs[name] = c.compress(v, name).tolist()
    return outputs


def test_match_tensor():
    v = torch.randn(7, 6, 14, generator=torch.Generator().manual_seed(85))
    reduced = r.combine(v).numpy()
    for key in c.PLAYERS:
        take = (
            slice(None) if key == "base" else slice(6, None) if key in c.TESTERS else slice(None, 6)
        )
        x = c.compress(v.numpy(), key)
        assert np.array_equal(c.aggregate(x, key, len(x)), reduced[:, take])


def test_orders(obs):
    n = 9
    x = obs[:n]
    raw = dummy(n)
    for view in c.rank.VIEWS:
        saved = c.describe(view, x, raw)
        actions, probs = c.policies(view, x, raw, saved)
        assert saved["orders_verified"] == n * 720
        assert saved["active_logits"] == n * 6 * (10 + 9 * 2 + 3 * 8)
        order = np.array([2, 4, 0, 1, 5, 3])
        changed = [{**v, "options": [v["options"][i] for i in order]} for v in x]
        again = c.describe(view, changed, raw)
        for name in c.DESIGNERS:
            np.testing.assert_array_equal(order[again["choices"][name]], actions[name])
        for name in c.TESTERS:
            assert actions[name].tolist() == again["choices"][name]
            assert np.allclose(probs[name].sum(1), 1)
        altered = deepcopy(saved)
        altered["choices"]["base"][2] = 7
        with pytest.raises(ValueError, match="decisions"):
            c.policies(view, x, raw, altered)


def test_ties(obs):
    x = obs[:6]
    d = dummy(len(x))
    d = {k: np.zeros_like(v).tolist() for k, v in d.items()}
    for row in d["base"]:
        for j in row:
            j[2] = -1.25
            j[3] = -1.5
    saved = c.describe("ranked", x, d)
    assert saved["ties"]["base"] == len(x)
    assert saved["choices"]["base"] == [c.rank.ordering(o)[0] for o in x]
    assert saved["choices"][c.TESTERS[0]] == [1] * len(x)
    ids = np.array(c.rank.ordering(x[0]))
    with pytest.raises(ValueError, match="Designer"):
        c.permutation_check(ids, np.zeros((1, 6)), np.array([(ids[0] + 1) % 6]), np.zeros((6, 8)))


def test_original(obs):
    x = obs[:6]
    raw = dummy(len(x), True)
    saved = c.describe("original", x, raw)
    assert saved["orders_verified"] == 0
    check = dict(choices=saved["choices"], logits=raw)
    a, b = c.prior.check_models(check, "ordered", len(x))
    aa, bb = c.policies("original", x, raw, saved)
    for name in a:
        assert np.array_equal(a[name], aa[name])
    for name in b:
        assert np.array_equal(b[name], bb[name])


def test_invalid(obs):
    x = obs[:6]
    raw = dummy(len(x))
    for bad in (1e99, 0.1, float("inf"), True):
        d = deepcopy(raw)
        d["base"][0][0][0] = bad
        with pytest.raises(ValueError):
            c.describe("plain", x, d)
    raw.pop("base")
    with pytest.raises(ValueError):
        c.describe("plain", x, raw)


def test_duplicates(obs):
    assert c.duplicates(obs, "original") == []
    assert [len(v) for v in c.duplicates(obs, "plain")] == [3, 3, 3]
    assert [len(v) for v in c.duplicates(obs, "ranked")] == [2, 2]
    for group in c.duplicates(obs, "plain"):
        assert len({row for row, _ in group}) == len(group)


def test_rules(obs):
    x = obs[:6]
    first = r.k.read(r.k.a.FIT)
    with pytest.raises(ValueError):
        c.controls(x, dict(ridge=first["ridge"], ordinal=[0] * 34))
    training = dict(ridge=first["ridge"], ordinal=[0.0] * 34)
    actions = c.controls(x, training)
    assert actions["first"] == actions["ordinal"] == [0] * len(x)
    assert set(actions) == set(c.RULES)
    actions.pop("ordinal")
    c.prior.controls(actions, x)
