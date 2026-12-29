"""One-at-a-time feedback, compatible changes and a transferred interaction control."""

import itertools

import numpy as np
import pytest

from atompile import tooth_combinations as q


def synthetic():
    terms = np.zeros((8, 16, 256), dtype=np.int64)
    # Favor changing two adjacent teeth across the seam. Doing both costs extra.
    a, b = q.c.LETTERS[:, :2].T
    loss = (a != 1) * 100 + (b != 3) * 200 + ((a == 1) & (b == 3)) * 500
    terms[:, 15] = loss
    return terms


@pytest.mark.parametrize("phases", [1, 2])
def test_reconstruct(phases):
    raw = synthetic()
    feedback = q.Feedback.measure("0" * 16, raw * phases, phases)
    entries = feedback.pack()
    assert len(entries["costs"]) == 49
    assert q.Feedback.unpack(entries).pack() == entries
    options = q.changes(feedback.start)
    assert len(np.unique(options, axis=0)) == 49
    actual = q.observed(raw * phases, options)
    np.testing.assert_array_equal(feedback.add(options), actual)
    assert q.encode(feedback.order[:, 0]) == "3" + "0" * 14 + "1"
    np.testing.assert_array_equal(q.order("physical", feedback)[2], [0, 1, 2, 3])
    np.testing.assert_array_equal(q.order("ranked", feedback)[0], [3, 0, 1, 2])
    assert q.codebook(feedback).split()[0] == "301/000"
    assert q.codebook(feedback).split()[-1] == "102/000"
    variants = q.menu(feedback, "0" * 16, raw, set())
    assert tuple(variants) == q.ARMS
    assert variants["single"] == variants["separate"] == "3" + "0" * 15
    assert variants["independent"] == "3" + "0" * 14 + "1"
    assert variants["corrected"] == variants["separate"]
    assert q.corrected(feedback, raw, set(), True) == variants["corrected"]
    combined = q.digits(variants["independent"])[None]
    assert (q.observed(raw * phases, combined) == 500 * phases).all()
    assert (feedback.add(combined) == 0).all()
    assert q.corrected(feedback, raw, {q.game.read(variants["single"])}) == "3" + "0" * 14 + "2"


def test_lift():
    # Local changes arise on top of different neighbor responses. The corrected
    # solution is exact for any sum of unary changes and a common offset.
    rng = np.random.default_rng(716)
    other = rng.integers(0, 5000, (8, 16, 256))
    extra = rng.integers(0, 5000, (8, 16, 4))
    changed = other * 2 + extra[:, :, q.c.LETTERS[:, 2]]
    word = "1320022300312011"
    feedback = q.Feedback.measure(word, changed, 2)
    factors = {
        sites: costs.tolist() for sites, costs in zip(q.c.WINDOWS, changed.sum(0), strict=True)
    }
    solution = q.c.optimum(factors, set())["word"]
    assert q.corrected(feedback, other, set()) == solution
    # Duplicate readings on both phases cannot change a decision.
    assert q.candidates(feedback, set()) == q.candidates(q.Feedback.unpack(feedback.pack()), set())


def test_compatible():
    subsets = set(itertools.combinations(range(16), 0))
    for k in range(1, 5):
        subsets.update(
            indices
            for indices in itertools.combinations(range(16), k)
            if all(4 <= abs(a - b) <= 12 for a, b in itertools.combinations(indices, 2))
        )
    masks = q.compatible()
    assert len(subsets) == len(masks) == 173
    assert {tuple(np.where(x)[0]) for x in masks} == subsets
    rng = np.random.default_rng(973)
    terms = rng.integers(0, 1000, (8, 16, 256))
    f = q.Feedback.measure("3032" * 4, terms, 1)
    for _ in range(3):
        v = np.where(masks, rng.integers(0, 4, masks.shape), f.start)
        np.testing.assert_array_equal(f.add(v), q.observed(terms, v))


def test_near_limits():
    f = q.Feedback.measure("0" * 16, synthetic(), 1)
    for phases in [1, 2]:
        x = np.full((16, 4, 8), f.fine * phases, dtype=np.int64)
        x[:, 0] = 0
        g = q.Feedback(f.draft, phases, x)
        a = q.digits("1" * 16)[None]
        assert g.add(a).sum() == 16 * 8 * g.fine
        assert q.codebook(g).split()[0] == "012/999"
        assert q.candidates(g, set())["greedy"] == "0" * 16
        assert q.pick(g, np.r_[a, g.start[None]], set()).tolist() == g.start.tolist()
    entries = f.pack()
    bad = [
        dict(entries, phases=True),
        dict(entries, flavor="answer"),
        dict(entries, costs=entries["costs"][:-1]),
    ]
    for item in bad:
        with pytest.raises(ValueError):
            q.Feedback.unpack(item)
    for v in (True, -1, 1.5, 2 * f.fine + 1):
        entries["costs"][0][0] = v
        with pytest.raises(ValueError):
            q.Feedback.unpack(entries)
    x = f.costs.copy()
    x[-1, 0, 0] += 1
    with pytest.raises(ValueError, match="identical"):
        q.Feedback(f.draft, 1, x)
    with pytest.raises(ValueError):
        q.order("empty", f)


def test_separation():
    assert len(set(q.LOCATIONS)) == 32
    assert len(set(q.TEST)) == 480
    assert q.BANDS == 15
    for part in q.game.PARTS:
        assert not set(q.OFFSETS).intersection(q.game.OFFSETS[part])
        assert not set(q.c.torques(part)).intersection(
            {x for question in q.TEST for x in question.loads}
        )
    f = q.Feedback.measure("0" * 16, synthetic(), 1)
    text = [q.prompt(q.TEST[7], f, k) for k in q.ORDERS]
    assert text[0].replace("cut ID", "cost rank") == text[1]
