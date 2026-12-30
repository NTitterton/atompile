"""Check matched checkpoints and the derivative through the instantaneous response."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nanollm.workshop import reply_audit as a  # noqa: E402

m, b = a.model, a.rule


def test_protocol():
    cfg = m.settings()
    for mode in b.MODES:
        run = m.b.sweep.verify_file(m.FITS[mode], cfg["earlier"][mode])["run"]
        plan = m.experiment(mode, run)
        assert run["training"] == plan["training"] and plan["markers"] == run["markers"]
        assert len(set(plan["anchors"].values())) == 3
    for change in (dict(epochs=9), dict(tester_kl=0.01), dict(branches=["floor"])):
        with pytest.raises(ValueError):
            b.check(cfg | change)


@pytest.mark.parametrize("role", b.ROLES)
def test_update(role):
    rng = np.random.default_rng(191)
    y = rng.integers(10, 500, (5, b.N, 8), dtype=np.int64) * b.g.c.DENOM
    inc = np.array([1, 300, 430, 510, 610], dtype=np.int64) * b.g.c.DENOM
    x = torch.tensor(rng.normal(size=(5, b.N)), requires_grad=True)
    anchor = torch.tensor(rng.normal(size=x.shape), requires_grad=True)
    delta = torch.tensor(b.g.gains(y, inc))
    out = m.losses(x, delta, anchor, role)
    source = x.detach().numpy()
    neutral = anchor.detach().numpy()
    direct = b.evaluate(y, inc, source, neutral, role)
    assert set(direct) == set(out)
    for key, v in out.items():
        np.testing.assert_allclose(direct[key], v.detach().numpy(), atol=5e-13, rtol=5e-13)
    out["loss"].sum().backward()
    assert anchor.grad is None
    test = rng.normal(size=x.shape)
    h = 0.0001

    def obj(step):
        return b.evaluate(y, inc, source + step * test, neutral, role)["loss"]

    np.testing.assert_allclose(
        (test * x.grad.numpy()).sum(1), (obj(h) - obj(-h)) / (2 * h), atol=1e-9, rtol=1e-6
    )
    for bad in [delta[:, :-1], delta.double(), delta[:1]]:
        with pytest.raises(ValueError):
            m.losses(x, bad, anchor, role)


def test_training():
    if not m.REPORT.exists():
        pytest.skip("Awaiting the sealed Best Reply training runs")
    summary = m.fit.read(m.REPORT)
    assert summary["protocol"] == m.SPEC and summary["audit"] == m.digest(Path(a.__file__))
    assert set(summary["modes"]) == set(b.MODES)
    for entry in summary["modes"].values():
        assert all(
            v["updates"] == 768 and v["max_mean_error"] < 1e-8 for v in entry["checks"].values()
        )
        assert entry["run"]["source"] == m.source()
