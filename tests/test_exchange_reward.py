"""Both policy gradients, legal support and padding against independent enumeration."""

import numpy as np
import pytest
import torch

from nanollm.workshop import exchange_reward as g

a = g.a


def examples():
    key = "a" * 64
    pieces = [
        [-1, [1, 2], 0, 120, -2, 2],
        [-1, [3, 4], 60, 146, 17, 14],
        [1, [8, 9], 85, 157, 12, 72],
        [1, [10, 11], 180, 129, -6, 42],
    ]
    chains = sorted(pieces, key=lambda ch: a.api.order(key, *ch[:2]))
    i, j, k, last = [chains.index(c) for c in pieces]
    rows = [
        dict(
            id="a", parent=key, chains=chains, pairs=[[i, last], [j, k], [j, last]], screen="B+++"
        ),
        dict(id="b", parent=key, chains=chains, pairs=[[i, k], [j, last]], screen="+C+"),
    ]
    x = np.zeros((3, 16), dtype=np.int64)
    x[0, :] = [500, 500, 370, 500, 500, 600, 800, 900] * 2
    x[1, :] = 370
    x[2, :] = a.t.FAILED
    y = np.full((2, 16), 123, dtype=np.int64)
    y[:, 8:] = 99999
    return rows, [x, y]


def test_gradients():
    rows, raw = examples()
    cfg = dict(designer_kl=0.025, tester_kl=0.05)
    torch.manual_seed(510)
    z = torch.randn(2, g.WIDTH, dtype=torch.float64, requires_grad=True)
    q = torch.randn(2, 8, dtype=torch.float64, requires_grad=True)
    anchor = torch.randn_like(z, requires_grad=True)
    games = g.pack(rows, raw, "cpu")
    assert games.active.tolist() == [0]
    objectives = g.objectives(z, games.take(slice(None)), anchor, q, cfg)
    goal = g.teacher(z[:1], games.take([0]))
    saved = z.detach().numpy()
    reference = anchor.detach().numpy()
    test = q.detach().numpy()
    assert goal.item() == pytest.approx(a.metrics(rows[0], raw[0], saved[0], cfg)["loss"])
    for i, (row, values) in enumerate(zip(rows, raw, strict=True)):
        expected = a.metrics(row, values, saved[i], cfg, reference[i], test[i])
        for key, v in expected.items():
            assert objectives[key][i].item() == pytest.approx(v, abs=1e-12)
    dz, dq, da = torch.autograd.grad(objectives["loss"].sum(), (z, q, anchor), allow_unused=True)
    assert dq is None and da is None
    assert dz[:, 4:].eq(0).all() and torch.max(torch.abs(dz[1])) > 0
    d2, dq, da = torch.autograd.grad(
        objectives["tester_loss"].sum(), (z, q, anchor), allow_unused=True
    )
    assert d2 is None and da is None
    eps = 1e-5
    for which, name, grad in ((saved, "loss", dz), (test, "tester_loss", dq)):
        for k in range(4 if name == "loss" else 8):

            def value(delta, which=which, k=k, name=name):
                u, b = saved[0].copy(), test[0].copy()
                (u if which is saved else b)[k] += delta
                return a.metrics(rows[0], raw[0], u, cfg, reference[0], b)[name]

            assert grad[0, k].item() == pytest.approx(
                (value(eps) - value(-eps)) / (2 * eps), abs=1e-10
            )


def test_legal_only_and_shift_invariance():
    rows, raw = examples()
    games = g.pack(rows, raw, "cpu")
    z = torch.zeros((2, g.WIDTH))
    lp, p = g.logp(z, games.edge, games.valid)
    np.testing.assert_allclose(p, [[1 / 3] * 3, [0.5, 0.5, 0.0]])
    assert lp[1, -1].item() == 0 and lp.isfinite().all()
    shifted = z.clone()
    shifted[:, 4:] = 1e9
    for k, ch in enumerate(rows[0]["chains"]):
        shifted[:, k] += 100 if ch[0] > 0 else -30
    _, q = g.logp(shifted, games.edge, games.valid)
    torch.testing.assert_close(p, q)
    gains = [v.copy() for v in raw]
    gains[0][0, 8:] = -123
    assert g.pack(rows, gains, "cpu").reward.equal(games.reward)
    for broken in ([], raw[::-1], raw[:1]):
        with pytest.raises(ValueError):
            g.pack(rows, broken, "cpu")
