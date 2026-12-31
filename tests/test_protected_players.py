"""Preserve float32 scores, legal actions, report assignment and prediction order."""

from __future__ import annotations

import json

import numpy as np
import pytest

from atompile import protected_choices as d
from nanollm.workshop import protected_players as r

p = d.p


def sample(n):
    rng = np.random.default_rng(8254)
    return {k: rng.standard_normal((n, d.dims(k)), dtype=np.float32) for k in d.order.SCORES}


def test_bit_exact_rows():
    raw = sample(3)
    raw["base"][1, 2] = -0.0
    packed = d.pack(raw, 3)
    assert len(packed) == 16
    assert sum(len(v) for v in packed.values()) == 3 * 864 * 8
    for k, z in d.unpack(packed, 3).items():
        assert raw[k].tobytes() == z.tobytes()
    for replacement in (
        None,
        packed["base"][:-8],
        packed["base"].upper(),
        "0000807f" + packed["base"][8:],
        "abcd" * 20,
    ):
        with pytest.raises(ValueError):
            d.unpack(dict(packed, base=replacement), 3)
    raw["base"][2, 3] = np.nan
    with pytest.raises(ValueError):
        d.pack(raw, 3)


def test_legal_mean_logp_and_counterfactual_rule():
    n = 17
    words = [p.s.name(4319802 * i) for i in range(n)]
    legs = np.array([[j for j in range(64) if j % 4 != int(w[j // 4])] for w in words])
    data = sample(n)

    def take(k):
        return np.take_along_axis(data[k][:, :64], legs, axis=1)

    prior = np.random.default_rng(54).integers(-p.SCALE, p.SCALE, (n, 48))
    inputs = dict(neighbors=prior, prior=-prior)
    got, _ = d.read_network(words, d.pack(data, n), inputs)
    frozen = take("base")
    assert np.array_equal(got["base"], frozen.argmax(1))
    for name, (group, role) in d.ROLES.items():
        base = prior if name == "net" else -prior
        # The normalization contributes an action-independent constant to each score.
        votes = []
        for j in d.SEEDS:
            diff = (take(f"{group}-{role}-{j}") - frozen).astype(float)
            votes.append(np.tanh(diff - diff.mean(1, keepdims=True)) + 2 * base / p.SCALE)
        np.testing.assert_array_equal(got[name], np.mean(votes, axis=0).argmax(1))
    inputs["prior"] = prior
    swapped, _ = d.read_network(words, d.pack(data, n), inputs)
    for k in ("base", "net"):
        np.testing.assert_array_equal(got[k], swapped[k])
    for k in ("supervised", "uniform", "league"):
        assert (got[k] != swapped[k]).any()


def test_blocks_and_swaps():
    assert r.sequence(False) == d.KEYS
    assert r.sequence(True) == d.KEYS[4:] + d.KEYS[:4]
    assert d.variants("observed") == ("observed", "observed")
    assert d.variants("swap_model") == ("shifted", "observed")
    assert d.variants("swap_rule") == ("observed", "shifted")
    assert d.variants("swap_both") == ("shifted", "shifted")
    assert [i for j in range(d.CHUNKS) for i in range(p.N)[d.window(j)]] == list(range(2048))
    for label, j in (("next", 1), ("shifted", 4), ("observed", -1), ("observed", False)):
        with pytest.raises(ValueError):
            d.key(label, j)
    with pytest.raises(ValueError):
        d.variants("X")
    with pytest.raises(ValueError):
        d.decode(None, None, None, {})


def test_controlled_changes():
    n = 8
    words = [p.s.name(i * 41 + 3) for i in range(n)]
    raw = d.pack({k: np.zeros((n, d.dims(k)), dtype=np.float32) for k in d.order.SCORES}, n)
    zero = np.zeros((n, 48), dtype=np.int64)
    shifted = zero.copy()
    shifted[:, 47] = p.SCALE
    choices, diag = d.read_network(words, raw, dict(neighbors=zero, prior=shifted))
    assert all(np.all(choices[k] == 0) for k in ("base", "net"))
    assert all(np.all(choices[k] == 47) for k in ("supervised", "uniform", "league"))
    assert diag["net"]["tied"] == n and diag["league"]["tied"] == 0
    assert all(diag[k]["changed"] == 0 for k in d.ROLES)


def test_models():
    if not p.FIT.exists():
        pytest.skip("Awaiting protected weights")
    earlier, current = r.sealed(r.pin(p.FIT))
    assert earlier["training"] != current["training"]
    assert earlier["run"]["base"] == current["run"]["base"]
    with pytest.raises(ValueError):
        r.sealed(r.pin(r.r.FIT))


def test_repeated_ballot():
    if not p.PICKS.exists():
        pytest.skip("Awaiting two scoring passes")
    _, _, doc = r.checked(r.pin(p.PLAN), r.pin(p.INIT), r.pin(p.FIT), r.pin(p.PICKS))
    assert doc["logits_per_pass"] == 3_538_944
    assert all(len(g) == 8 for g in doc["runs"])
    assert set(doc["shifts"]) == set(p.MODES)
    assert all(doc["shifts"]["swap_rule"][k] == 0 for k in ("net", "base"))
    assert all(doc["shifts"]["swap_model"][k] == 0 for k in p.RULES)
    assert doc["observed"] == r.pin(p.INIT)
    assert json.loads(p.PICKS.read_bytes()) == doc
