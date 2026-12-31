"""Contrast coding, symmetry, grouping and agreement with the original training labels."""

import json

import numpy as np
import pytest

from atompile import neighbor_panels as study
from atompile import tooth_neighbors as p

game = p.launch


def test_code_and_wraparound():
    code = np.array(p.SIGNS, dtype=int)
    assert np.array_equal(code.T @ code, 4 * np.eye(3))
    assert not np.any(code.sum(0))
    words = ["0123" * 4, "3" + "1" * 14 + "2"]
    x = p.design(words)
    assert x.shape == (2, 336)
    for i, w in enumerate(words):
        values = [code[int(a)] for a in w]
        assert np.array_equal(x[i, :48].reshape(16, 3), values)
        for d, terms in zip((1, 2), x[i, 48:].reshape(2, 16, 3, 3), strict=True):
            for j in range(16):
                assert np.array_equal(terms[j], np.outer(values[j], values[(j + d) % 16]))


@pytest.mark.parametrize(
    "bad", [((0,),), ((9,),), ((1, 1),), ((1,), (1,)), ((2, 1),), ((True,),), ((1, 2, 3),), [1]]
)
def test_bad_displacements(bad):
    with pytest.raises(ValueError):
        p.design(["0" * 16], bad)


def test_one_interaction_uses_both_ends_even_across_zero():
    weights = np.zeros(336, dtype=np.int64)
    weights[48 + 9 * 15 + 3 * 2 + 1] = p.SCALE
    q = p.Prior(p.LOCAL, tuple(weights.tolist()))
    word = "0" * 16
    scores = q.scores([word])[0]
    assert set(np.flatnonzero(scores)) == {0, 2, 45, 46}
    assert set(scores) == {0, -2 * p.SCALE}
    assert np.array_equal(scores, p.differences([word]) @ weights)
    for i, other in enumerate(game.edits(word)[1:]):
        inverse = game.edits(other).index(word) - 1
        assert q.scores([other])[0, inverse] == -scores[i]


def test_fit_holds_out_whole_groups():
    rng = np.random.default_rng(75393)
    words = [game.screen.name(int(k)) for k in rng.integers(0, 2**32, size=16)]
    changes = rng.integers(-10, 11, size=(16, 48), dtype=np.int64)
    full, out = p.solve(words, changes)
    alternate = changes.copy()
    alternate[4::8] += 62
    changed, held = p.solve(words, alternate)
    assert full != changed
    assert np.array_equal(out[4::8], held[4::8])
    assert not np.array_equal(out[3::8], held[3::8])
    # Fit an independent dense system, discarding both groups in fold 4 first.
    train = np.arange(len(words)) % 8 != 4
    x = p.design([v for w in words for v in game.edits(w)]).reshape(len(words), 49, 336)
    a = (x[:, 1:] - x[:, :1]).astype(float)
    m = a[train].reshape(-1, 336)
    coef = np.linalg.solve(m.T @ m + 900 * np.eye(336), m.T @ changes[train].ravel())
    assert np.array_equal(out[~train], a[~train] @ np.rint(p.SCALE * coef))
    assert p.solve(words, changes, validate=False) == (full, None)
    with pytest.raises(ValueError):
        p.solve(words[:-1], changes[:-1])
    with pytest.raises(ValueError):
        p.solve(words, changes.astype(np.float64))
    with pytest.raises(ValueError):
        p.solve([words[0]] * 16, changes)


def test_training_cases_are_fixed():
    words, changes, old = study.training()
    assert len(words) == len(set(words)) == 512
    totals = changes.sum(2)
    assert totals.shape == (512, 48)
    ref = study.development(words, totals)
    assert ref["maximum"] == 2923
    assert {k: v["positive"] for k, v in ref["choices"].items()} == dict(
        table=1509,
        singles=1520,
        adjacent=1753,
        distant=1425,
        neighbors_10=1816,
        neighbors_150=1823,
        neighbors=1833,
    )
    assert len(ref["weights"]["neighbors"]) == len(ref["weights"]["distant"]) == 336
    assert old == game.prior(words, changes)
    if study.DEV.exists():
        assert game.stamp(ref) == game.stamp(json.loads(study.DEV.read_bytes()))


def test_table_excludes_same_fold():
    words, changes, _ = study.training()
    totals = changes.sum(2)
    selection = p.table(words, totals)
    for fold in range(8):
        mass = {}
        for i, w in enumerate(words):
            if i % 8 == fold:
                continue
            for j, v in enumerate(game.edits(w)[1:]):
                k = j // 3
                mass.setdefault((k, w[k], v[k]), []).append(max(0, int(totals[i, j])))
        assert len(mass) == 192
        for i in range(fold, len(words), 8):
            w = words[i]
            scores = []
            for j, v in enumerate(game.edits(w)[1:]):
                values = mass[(j // 3, w[j // 3], v[j // 3])]
                scores.append(sum(values) / len(values))
            assert selection[i] == scores.index(max(scores))
