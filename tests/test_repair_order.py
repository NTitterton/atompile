"""Score ordering, candidate alignment, reproducibility and padding without a GPU."""

import numpy as np
import pytest

from atompile import repair_order as m

s = m.series


def sample(n=3):
    rng = np.random.default_rng(281723)
    return {
        k: rng.standard_normal(
            (n, m.m.old.raw.width(k.partition("-")[2] if k != "base" else k)), dtype=np.float32
        )
        for k in m.SCORES
    }


def test_legal_and_centered_choices():
    words = [s.s.name(971 * i + 1) for i in range(3)]
    raw = sample()
    rule = s.conditions()[0]
    prior = rule.scores(words)
    assert set(m.MODELS) == set(s.MODEL)
    orders, report = m.decode(words, rule, raw)
    assert report["logits"] == 3 * (72 + 3 * (64 * 4 + 8))
    assert report["corrections_per_seed"] == 3 * 48
    assert orders == m.decode(words, rule, {k: x.tolist() for k, x in raw.items()})[0]
    # Independent direct computation from each legal column in each model.
    for i, w in enumerate(words):
        for key, (family, role, center) in m.MODELS.items():
            cols = [4 * j + b for j, a in enumerate(w) for b in range(4) if b != int(a)]
            terms = []
            for seed in m.SEEDS:
                z = raw[f"{family}-{role}-{seed}"][i, cols] - raw["base"][i, cols]
                z = z.astype(np.float64)
                if center:
                    z -= z.mean()
                logits = (2 * prior[i]) / m.c.SCALE + np.tanh(z)
                terms.append(logits - np.log(np.exp(logits).sum()))
            expected = list(np.argsort(-np.mean(terms, axis=0), kind="stable"))
            assert orders[w][key] == expected
    for key in ("base", "new-tester-" + str(m.SEEDS[0])):
        wrong = dict(raw)
        wrong.pop(key)
        with pytest.raises(ValueError):
            m.decode(words, rule, wrong)
    with pytest.raises(ValueError):
        m.decode(words[::-1], rule, raw)
    raw["base"][1, 4] = np.nan
    with pytest.raises(ValueError):
        m.decode(words, rule, raw)


def test_frozen_rows_and_ties():
    rule = s.model.Prior(s.model.LOCAL, (0,) * 336)
    w = "1" * 16
    z = {k: np.zeros_like(v) for k, v in sample(1).items()}
    for k, row in z.items():
        if k != "base":
            row[:] = 40
    orders, summary = m.decode([w], rule, z)
    assert all(row == list(range(48)) for row in orders[w].values())
    assert summary["policies"]["original"]["saturated"] == [48] * 3
    assert summary["policies"]["recenter"]["saturated"] == [0] * 3
    assert all(row["ties"] == 1 and row["changed"] == 0 for row in summary["policies"].values())


@pytest.mark.parametrize("n", [0, 1, 2, 15, 16, 17, 127, 128, 129, 256, 639, 640])
def test_batches(n):
    texts = [str(j) for j in range(n)]
    padded = m.padded(texts)
    assert padded[:n] == texts and len(padded) == 16 * ((n + 15) // 16)
    if n % 16:
        assert padded[n:] == [texts[16 * (n // 16)]] * (16 - n % 16)
    if not n:
        assert m.decode([], None, {})[0] == {}


def test_no_repeat_or_lost_request():
    word = "1" * 16
    outcome = s.s.Outcome(1, 0, "e" * 64)
    report = m.inputs([word], {word: outcome})
    assert report == [s.g.prompt(word, outcome)]
    with pytest.raises(ValueError):
        m.inputs([word], {})
    with pytest.raises(ValueError):
        m.padded(report * 2)
    with pytest.raises(ValueError):
        m.extract({}, True)
