"""Independent ranking formulas and accounting for rejected geometries."""

import hashlib
from itertools import combinations

import numpy as np
import pytest

from atompile import bridge_search as s
from atompile.fetch import digest

a, b = s.p, s.b


def test_normal():
    n, w = 257, 36
    rng = np.random.default_rng(29241)
    ids = np.stack([rng.choice(w, size=15, replace=False) for _ in range(n)])
    x = np.zeros((n, w), np.int64)
    x[np.arange(n)[:, None], ids] = 1
    margins, guesses = rng.integers(-100000, 100000, size=(2, n, 4))
    bank = a.Bank(ids, guesses, margins)
    gram, rhs = s.normal(bank, w)
    assert np.array_equal(gram, x.T @ x + 32 * np.eye(w))
    assert np.array_equal(rhs, x.T @ (margins - guesses))
    beta = s.fit_ridge(bank, width=w)
    expected = np.linalg.lstsq(
        np.vstack([x, np.eye(w) * np.sqrt(32)]),
        np.vstack([margins - guesses, np.zeros((w, 4))]),
        rcond=None,
    )[0]
    np.testing.assert_allclose(beta, expected, atol=1e-9, rtol=0)
    assert np.array_equal(beta, s.fit_ridge(bank, beta.tolist(), width=w))
    beta[0, 1] += 0.1
    with pytest.raises(ValueError):
        s.fit_ridge(bank, beta, width=w)
    ids[1, :2] = 3
    with pytest.raises(ValueError):
        s.normal(bank, w)


def fixture():
    rng = np.random.default_rng(18499)
    table = np.full((97, 97), -1, int)
    for i, (j, k) in enumerate(combinations(range(49), 2)):
        table[j, k] = i
    angles = {
        axis + sign: 24 + 3 * j + int(sign == "+") * 0.5
        for j, axis in enumerate(b.AXES)
        for sign in "+-"
    }
    f = {"angles_mdeg": angles}
    single = rng.integers(-500000, 500000, (97, 4), dtype=np.int64)
    pair = rng.integers(-800000, 800000, (97, 97, 4), dtype=np.int64)
    gain = rng.integers(-100, 100, size=97)
    ridge = rng.normal(size=(a.ACTIVE, 4)) * a.UNIT
    logits = {
        k: rng.normal(size=(a.CONTEXTS, a.WIDTH)).astype(np.float32) for k in ("base", *s.SEPARATE)
    }
    model = s.Model(f, (single, pair), table, gain, ridge, s.correction(logits))
    ids = np.array([[0, 2, 3, 4, 9, 11, i, j] for i, j in combinations(range(20, 35), 2)], np.uint8)
    return model, ids, logits


def test_rankings():
    model, ids, logits = fixture()
    scores, axes = s.policy(model, ids, attacks=True)
    actual = np.stack([scores[k] for k in s.METHODS])
    for n in (1, 19, 1000):
        assert np.array_equal(actual, s.evaluate(model, ids, n))
    assert len(s.METHODS) == 17 and len(axes) == 16 and "gain" not in axes
    for i in (0, 13, len(ids) - 1):
        v = ids[i]
        assert scores["gain"][i] == sum(model.gain[j] for j in v)
        r = sum(model.network[0][j] for j in v)
        pairs = list(combinations(v, 2))
        t = r + sum(model.network[1][a, b] for a, b in pairs)
        prior = b.angular(model.features, t[None, :])[0]
        assert scores["pair"][i] == prior.min()
        assert scores["single"][i] == b.angular(model.features, r[None, :]).min()
        assert axes["pair"][i] == prior.argmin()
        seen = [model.markers[j, k] for j, k in pairs[:-1]]
        assert len(seen) == 27
        prior = prior.clip(-10 * a.UNIT, 10 * a.UNIT)
        ridge = prior + sum(model.ridge[j] for j in seen) * 15 / 27
        assert scores["ridge"][i] == round(ridge.min())
        assert axes["ridge"][i] == np.rint(ridge).argmin()
        base = logits["base"][seen].astype(float)
        assert scores["native"][i] == round((base[:, 0] - base[:, 1]).mean() * a.UNIT)
        assert axes["native"][i] == base[:, 2:].mean(0).argmax()
        for phase in a.STAGES:
            design = []
            attack = []
            x = 4 * prior.min() / a.UNIT
            y = -4 * prior / a.UNIT
            for seed in a.SEEDS:
                name = f"{phase}-{seed}"
                z = logits[name][seen].astype(float) - base
                d = x + np.mean(2 * np.tanh((z[:, 0] - z[:, 1]) / 2))
                c = y + np.mean(2 * np.tanh(z[:, 2:] / 2), axis=0)
                assert scores[name][i] == round(d * a.UNIT)
                assert axes[name][i] == np.argmax(c)
                design.append(d)
                attack.append(c)
            assert scores[phase][i] == round(np.mean(design) * a.UNIT)
            assert axes[phase][i] == np.argmax(np.mean(attack, axis=0))


def test_budget():
    assert s.settings()["sample_count"] == 1024
    assert len(s.FORCE) == 8 and len(s.REFINE) == 2
    x = s.rank(np.array([-3, 1, 2, 1, 2], np.int64))
    assert x.tolist() == [2, 4, 1, 3, 0]
    v = s.visit(x, lambda i: "eligible" if i % 2 else "imbalance", 2)
    assert v["accepted"] == [1, 3]
    assert v["ranks"] == [3, 4]
    assert v["attempts"] == 4 and v["failed"] == {"imbalance": 2}
    with pytest.raises(ValueError):
        s.visit(x, lambda i: "eligible", 8)
    with pytest.raises(ValueError):
        s.visit(x, lambda i: "unexplained", 1)
    with pytest.raises(ValueError):
        s.visit(np.array([0, 0]), lambda i: "eligible", 2)
    with pytest.raises(ValueError):
        s.ok({"status": "eligible", "k_A2": 3})
    with pytest.raises(ValueError):
        s.ok({"status": "imbalance", "margin": 0})


def test_sample_keys():
    def key(i):
        return hashlib.sha256(f"bridge-game-1/sample/16/{i}".encode()).hexdigest()

    assert s.shuffled(16, 4001).tolist() == sorted(range(4001), key=key)
    assert not np.array_equal(s.shuffled(16, 4001), s.shuffled(20, 4001))


def test_shortlists(monkeypatch):
    model, ids, _ = fixture()
    monkeypatch.setattr(s.b, "matrix", lambda f, level: ids)
    monkeypatch.setattr(s, "DRAW", 30)
    cat = dict(count=len(ids), sha256=a.pack(ids, "u1"))
    seen = set()

    def inspect(level, i, paths):
        assert paths == b.action(ids[i].tolist())
        assert i not in seen
        seen.add(i)
        if i % 3 == 0:
            return dict(status="imbalance")
        return dict(status="eligible", carbon_sha256=b.stamp(paths), caps=2, drift_A=0.02)

    summary, data = s.search(16, model, inspect, 9, cat)
    assert summary["geometry_checked"] == len(seen)
    assert summary["to_solve"] == len(data["forecasts"])
    assert len(summary["first"]) == 17
    assert summary["to_solve"] == 30 + summary["distinct_shortlist"] - summary["sample_overlap"]
    assert all(len(z["axes"]) == 16 for z in data["forecasts"].values())
    seen.clear()
    assert (summary, data) == s.search(16, model, inspect, 37, cat)


@pytest.mark.skipif(not s.PICKS.exists(), reason="Await full search")
def test_real():
    doc, data = s.load(digest(s.PICKS))
    assert doc["programs"] == 2424022
    assert 3072 <= doc["to_solve"] <= 3480
    for v in data["by_carbon"].values():
        for m in s.METHODS:
            seq = v["choices"][m]
            assert seq["attempts"] == sum(seq["failed"].values()) + s.KEEP
            assert len(set(seq["accepted"])) == 8
