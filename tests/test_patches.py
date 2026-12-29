"""Examine the exact composition and inverse of an H16 site exchange."""

import numpy as np
import pytest

from nanollm.workshop import patches as p
from nanollm.workshop import swap_search as s


@pytest.mark.parametrize("seed,n", [(240317, 437), (240318, 389), (240319, 358)])
def test_chain_inventory(seed, n):
    start, _ = s.origin(seed)
    ids = np.array(start["removed_carbon_ids"])
    moves = p.choices(ids)
    assert len(moves) == n
    _, body = p.c.stock()
    gone, degree = p.absent(ids)
    for move in moves:
        for side, wanted in ((move.remove, False), (move.fill, True)):
            assert all(gone[i] == wanted for i in side)
            internal = []
            for i in side:
                links = p.graph()[i]
                assert sum(k not in side and not gone[k] for k in links) == 1
                internal.append(sum(k in side for k in links))
            assert sorted(internal) == [1, 1] + [2] * (len(side) - 2)
        assert not any(k in move.fill for i in move.remove for k in p.graph()[i])
    for move in moves:
        try:
            new, result = p.realize(ids, move)
        except p.c.Rejected:
            continue
        restored, origin = p.realize(new, move.reversed())
        assert np.array_equal(restored, ids)
        assert np.array_equal(origin.part.atoms.xyz, body.build(ids).part.atoms.xyz)
        assert p.composition(origin.part) == p.composition(result.part)
        assert not np.array_equal(origin.part.atoms.xyz, result.part.atoms.xyz)
        assert all(degree[i] == 1 for i in move.fill)
        break
    else:
        pytest.fail("No feasible exchange")


def test_estimated_gain_bounds_change():
    q, _ = s.origin(240317)
    ids = np.array(q["removed_carbon_ids"])
    moves = p.choices(ids)
    estimate = p.estimate(ids, moves)
    top = max(moves, key=estimate.delta)
    assert estimate.score == q["proxy"]["score_A2"]
    new, edited = p.realize(ids, top)
    result = p.spring.screen(edited.part)
    assert 0 < result["score_A2"] - estimate.score <= estimate.delta(top) + 1e-7
    assert p.links().availability(new).shape == p.links().availability(ids).shape
    with pytest.raises(ValueError, match="Invalid exchange"):
        top.indices(new)
    with pytest.raises(ValueError, match="permitted"):
        p.realize(ids, p.Exchange(top.fill, top.fill))


def test_malformed_indices():
    q, _ = s.origin(240317)
    ids = np.array(q["removed_carbon_ids"])
    for a in [ids.astype(float), ids[::-1], np.r_[ids, ids[-1]], np.array([-1]), np.array([10**8])]:
        with pytest.raises(ValueError, match="carbon indices"):
            p.absent(a)
    with pytest.raises(ValueError, match="boundary"):
        p.absent(np.array([ids[0]]))
