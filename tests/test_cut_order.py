"""Compare the sorted ring iterator with enumeration and the original full feature vector."""

from itertools import islice, product

import numpy as np
import pytest

from atompile import cut_order as order

m = order.prior


@pytest.mark.parametrize("n,scale", [(4, 0), (5, 1), (6, 17)])
def test_exhaustive(n, scale):
    rng = np.random.default_rng(n)
    rows = rng.integers(-scale, scale + 1, (n, 4, 4, 4))

    def exact(word):
        return int(
            sum(rows[i, d, word[(i + 1) % n], word[(i + 2) % n]] for i, d in enumerate(word))
        )

    expected = [(exact(p), "".join(map(str, p))) for p in product(range(4), repeat=n)]
    expected.sort(key=lambda p: (-p[0], p[1]))
    ring = order.Ring(tuple(tuple(x) for x in rows.reshape(n, -1).tolist()))
    assert list(ring.ranked()) == expected
    assert all(ring.score(w) == v for v, w in expected)


@pytest.mark.parametrize("offsets,width", [((), 48), (m.LOCAL, 336)])
def test_matches_original_integer_fit(offsets, width):
    rng = np.random.default_rng(75750)
    # Exercise exact ordering beyond single-precision integer range.
    weights = tuple(rng.integers(-128 * m.SCALE, 128 * m.SCALE + 1, width).tolist())
    fit = m.Prior(offsets, weights)
    ring = order.Ring(order.terms(fit))
    pairs = list(islice(ring.ranked(), 512))
    assert len(set(w for v, w in pairs)) == 512
    assert pairs == sorted(pairs, key=lambda p: (-p[0], p[1]))
    words = [w for v, w in pairs]
    assert [v for v, w in pairs] == (m.design(words, offsets) @ np.asarray(weights)).tolist()
    assert all(ring.score(w) == v for v, w in pairs)
    for word, row in zip(words[:8], fit.scores(words[:8]), strict=True):
        edits = m.launch.edits(word)
        assert row.tolist() == [ring.score(w) - ring.score(word) for w in edits[1:]]


def test_every_tie_falls_back_to_lexical_order():
    ring = order.Ring(((0,) * 64,) * 16)
    assert list(islice(ring.ranked(), 256)) == [(0, m.launch.screen.name(i)) for i in range(256)]
    with pytest.raises(ValueError):
        order.terms(m.Prior(m.CONTROL, (1,) * 336))
    for word in ("0" * 15, "0" * 16 + "1", "4" * 16, 23):
        with pytest.raises(ValueError):
            ring.score(word)
    for rows in ((), ((0,) * 64,) * 17, ((False,) * 64,) * 16, ((3,) * 63,) * 16):
        with pytest.raises(ValueError):
            order.Ring(rows)


def test_seam_decides_first_and_last_teeth():
    parts = [[0] * 64 for _ in range(16)]
    parts[14][int("123", 4)] = 10
    parts[15][int("233", 4)] = 8
    ring = order.Ring(tuple(tuple(row) for row in parts))
    assert next(ring.ranked()) == (18, "33" + "0" * 12 + "12")
