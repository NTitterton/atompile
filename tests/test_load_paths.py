"""Check the response, site identities and derivatives on complete carbon graphs."""

import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.workshop import body_cuts as c
from nanollm.workshop import five_loads
from nanollm.workshop import load_paths as m


def test_routes():
    first = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [1, 4]])
    second = np.array([[0, 2], [4, 0], [4, 2], [1, 3]])
    assert m.via(5, first, second).tolist() == [-1, 1, 1, -1]
    with pytest.raises(ValueError, match="two-link"):
        m.via(5, first, np.array([[3, 4]]))


def test_tangent():
    gear = c.stock()[1].base
    g = m.Network.build(gear)
    work, energy = g.solve()
    d = g.influence(energy)
    two = g.center[len(g.first) :] < 0
    assert two.sum() == 36
    assert not c.stock()[1].allowed[g.sites[g.second[two]]].any()
    # Check the unique shared carbon by intersecting the direct neighbor lists.
    neighbors = [set() for _ in g.sites]
    for i, j in g.first:
        neighbors[i].add(j)
        neighbors[j].add(i)
    for (i, j), center in zip(g.second, g.center[len(g.first) :], strict=True):
        nodes = neighbors[i] & neighbors[j]
        if center < 0:
            assert len(nodes) == 2 and not c.stock()[1].allowed[g.sites[list(nodes)]].any()
        else:
            assert nodes == {center}
    assert np.all(d >= 0)
    assert np.allclose(energy.sum(0), work, atol=1e-11, rtol=0)
    assert np.allclose(d.sum(0), 2 * work + energy[len(g.first) :][~two].sum(0), atol=1e-11, rtol=0)
    choices = np.flatnonzero(c.stock()[1].allowed[g.sites])
    h = int(choices[np.argmax(d[choices].sum(1))])
    assert d[h] == pytest.approx(energy[g.incident(h)].sum(0), abs=1e-13)
    step = 2e-5
    w, _ = g.solve(weak=h, fraction=step)
    halved, _ = g.solve(weak=h, fraction=step / 2)
    numeric = (4 * halved - w - 3 * work) / step
    assert d[h] == pytest.approx(numeric, rel=5e-6, abs=1e-11)
    _, field = m.field(c.stock()[1])
    j = np.flatnonzero(c.stock()[1].sites == g.sites[h]).item()

    def lognorm(x):
        return np.log(np.linalg.norm(x, ord=8))

    assert field[j] / 10000 == pytest.approx((lognorm(w) - lognorm(work)) / step, rel=5e-5)
    for v in (-1, len(g.sites)):
        with pytest.raises(ValueError):
            g.incident(v)
    with pytest.raises(ValueError):
        g.solve(fraction=1, weak=h)
    with pytest.raises(ValueError):
        g.influence(energy[:, 0])


def test_original_and_shifted():
    prior = json.loads(Path("reports/opposed-loads-plan.json").read_bytes())
    parts = five_loads.fleet()
    for name, row in prior["spring"].items():
        g = m.Network.build(parts[name].machine.follower)
        before, _ = g.solve()
        assert 1 / before == pytest.approx(
            [row["stiffness_A2"][k] for k in ("04", "15", "26", "37")], rel=1e-9
        )
        if name == "updated-240318":
            changed, _ = g.solve(shifted=True)
            force = m.combinations(g.x, True)
            k, _ = m.sectors.equilibrium(g.x, g.first, g.second, force)
            assert 1 / changed == pytest.approx(k, rel=1e-9)
            assert not np.allclose(changed, before)


def test_cut():
    _, body = c.stock()
    history = json.loads(Path("reports/body-screen.json").read_bytes())
    ids = body.project([c.Slot(*x) for x in history["ring"]["slots"]])
    cut = body.build(ids)
    scores, mapping = m.field(body, cut)
    assert (scores > 0).all() and (mapping >= -1).all()
    assert np.array_equal(body.sites[mapping < 0], ids)
