"""Small examples must give the same probabilities alone and in both scoring blocks."""

import numpy as np
import pytest

from atompile import sign_duel as a

p, c = a.p, a.c

X = dict(
    mass_mDa=121998151,
    nominal_pN_nm=1070,
    estimate_udeg=[10000, 10700, 20000, 21900, 28500, 31500, 40000, 41200],
)


def test_inputs():
    q = a.question(X)
    assert q == X and q["estimate_udeg"] is not X["estimate_udeg"]
    for item in (
        [],
        {},
        dict(X, passed=False),
        dict(X, mass_mDa=bool),
        dict(X, mass_mDa=1),
        dict(X, nominal_pN_nm=1070.0),
        dict(X, nominal_pN_nm=1000),
        dict(X, estimate_udeg=[1000] * 7),
        dict(X, estimate_udeg=[100000] * 8),
        dict(X, estimate_udeg="43210000"),
    ):
        with pytest.raises(ValueError):
            a.question(item)


def test_required():
    assert a.required("base", None) == ["base"]
    assert len(a.required("league", None)) == 7
    assert len(a.required("fixed", p.SEEDS[1])) == 3
    for policy, seed in (
        ("base", p.SEEDS[0]),
        ("fixed", False),
        ("bogus", None),
        ("supervised", 0),
    ):
        with pytest.raises(ValueError):
            a.required(policy, seed)
    assert a.location(95) == (0, 380)
    assert a.location(96) == (1, 0)
    assert a.location(195) == (1, 396)
    for i in (-1, 196, True, 6.0):
        with pytest.raises(ValueError):
            a.location(i)


def test_match_grader():
    board = p.build()
    rng = np.random.default_rng(8015)
    raw = {
        str(j): c.pack(
            {k: rng.standard_normal((n, 16), dtype=np.float32) for k in c.order(False)}, j
        )
        for j, n in enumerate(c.CONTEXTS)
    }
    predictions, probes, fore, inspect, _ = c.forecasts(board, raw)
    blocks = [
        {k: v[s] for k, v in c.unpack(raw).items()} for s in (slice(None, 384), slice(384, None))
    ]
    for i in (0, 5, 95, 96, 97, 195):
        j, _ = a.location(i)
        x = board["evaluation"][i]["inputs"]
        for phase in a.POLICIES:
            for seed in (None,) if phase == "base" else (None, *p.SEEDS):
                key = phase if seed is None else f"{phase}-{seed}"
                data = a.choose(blocks[j], i, phase, seed)
                inferred = a.describe(x, phase, seed, data)
                f = inferred["forecaster"]
                assert f["values"] == predictions[key][i].tolist()
                assert f["by_order"] == fore[key][i].tolist()
                assert f["expected_passes"] == sum(f["values"])
                question = inferred["inspector"]
                if phase == "base":
                    assert question is None
                else:
                    assert question["values"] == probes[key][i].tolist()
                    assert question["by_order"] == inspect[key][i].tolist()
                    assert question["first"] == p.LABELS[probes[key][i].argmax()]


def test_remove_frozen_scores():
    scores = {k: np.ones((4, 16), np.float32) for k in a.required("league", None)}
    for v in scores.values():
        v[:, 1::2] = 3
    out = a.describe(X, "league", None, scores)
    margin, _ = c.rules.readouts([dict(inputs=X)])
    # Three identical seeds can round by one unit on averaging. The full
    # comparison in test_match_grader uses the actual reduction order.
    expected = c.rules.bernoulli(margin)[0]
    np.testing.assert_array_max_ulp(np.asarray(out["forecaster"]["values"]), expected, 1)
    # Exponentiating log(1/8) also incurs a rounding step.
    np.testing.assert_allclose(out["inspector"]["values"], 1 / 8, atol=2e-16, rtol=0)
    for raw in (
        {},
        dict(scores, base=scores["base"][:3]),
        dict(scores, base=scores["base"].astype(float)),
        dict(scores, base=scores["base"] * float("nan")),
    ):
        with pytest.raises(ValueError, match="finite"):
            a.describe(X, "league", None, raw)


def test_input_and_readouts_only(monkeypatch):
    seen = []
    values = [dict(player="base", id=5, shift=k, logits=[0] * 16) for k in p.SHIFTS]

    def rows(db, name, part):
        assert part == "test"
        seen.append(name)
        if name == "inputs":
            return iter([dict(id=i, **X) for i in range(p.TEST)])
        assert name == "readouts"
        return iter(values)

    monkeypatch.setattr(a.m.joined, "rows", rows)
    out = a.recorded(None, 5, "base")
    assert seen == ["inputs", "readouts"]
    assert out["forecaster"]["expected_passes"] == 4.0
    values.reverse()
    with pytest.raises(ValueError, match="order"):
        a.recorded(None, 5, "base")
