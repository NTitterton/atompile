"""Exercise the paired continuation and every score derivative with synthetic players."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import reward_fit as t  # noqa: E402

a, r, p = t.a, t.r, t.p


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(32))

    def forward(self, x, positions):
        assert positions.shape == (len(x), 16)
        return x + self.delta

    def trained(self):
        return [self.delta]

    def weights(self):
        return {"delta": self.delta.detach().cpu()}

    @torch.no_grad()
    def use(self, values):
        self.delta.copy_(values["delta"])


@pytest.mark.parametrize("opponent", ["league", "fixed"])
def test_half_units(opponent):
    rng = np.random.default_rng(23244)
    bank = rng.integers(0, p.DIVISOR + 1, (p.GROUP, 16, 16))
    cfg = p.hyperparameters(p.settings())
    z, before, ref, base = [rng.standard_normal((p.GROUP, 64)).astype(np.float32) for _ in range(4)]
    values, grads = a.replay(bank * 2, z, before, ref, base, cfg, opponent)
    old, prior = a.reference.replay(
        bank, np.arange(p.GROUP), z, before, cfg, opponent, anchors=(ref, base)
    )
    assert np.allclose(values, old, rtol=0, atol=1e-12) and np.allclose(
        grads, prior, rtol=0, atol=2.0e-9
    )
    odd = bank * 2 + 1
    latest, _ = a.replay(odd, z, before, ref, base, cfg, opponent)
    assert np.allclose(latest[:, 2] - values[:, 2], 1 / r.SCALE, rtol=0, atol=1e-14)
    odd[0, 0, 0] = r.SCALE + 1
    with pytest.raises(ValueError):
        a.replay(odd, z, before, ref, base, cfg, opponent)


def test_four_branches_and_recovery(monkeypatch, tmp_path):
    n = r.N
    monkeypatch.setattr(t.audit, "adapters", lambda home: None)
    rng = np.random.default_rng(2610)
    banks = [rng.integers(0, p.DIVISOR, r.SHAPE) * 2, rng.integers(0, r.SCALE, r.SHAPE)]
    states = t.fit.States(
        torch.tensor(rng.standard_normal((n, 32)), dtype=torch.float32),
        torch.arange(16).expand(n, 16),
    )
    cfg = p.hyperparameters(p.settings())
    seed = p.SEEDS[0]

    def check():
        return True

    base = Probe()
    canonical = t.run.final(base, states, check)
    old = canonical + torch.linspace(-0.1, 0.1, 64)[None, :]
    anchors = (old, canonical)
    previous = None
    keys = set()
    for name in r.LAYERS:
        weight = 1 if name.startswith("fine_") else 0
        pair = Probe(), Probe()
        values = torch.from_numpy(banks[weight] / r.SCALE)
        args = (tmp_path, seed, name, "job", states, values, base, pair, anchors, cfg, check)
        record = t.advance(*args)
        assert record == t.advance(*args)
        keys.update(record["adapters"].values())
        saved, z, proof = t.assess(
            tmp_path, "job", seed, name, *banks, tuple(x.numpy() for x in anchors), cfg, record
        )
        assert proof["gradient_error"] < 2e-9 and proof["error"] < 2e-10
        assert z.shape == (n, 64) and len(proof["history"]) == 8
        if previous:
            t.check_equal(previous, saved)
        previous = saved
    assert len(keys) == 8 and not base.delta.count_nonzero() and base.delta.grad is None
    previous["0.raw"][0, 0] += 1
    with pytest.raises(ValueError, match="Branches started"):
        t.check_equal(previous, t.audit.read(t.folder(tmp_path, seed, name) / "raw.safetensors"))
    (t.folder(tmp_path, seed, name) / "history.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Damaged"):
        t.advance(*args)


def test_posted_fit():
    if not a.FIT.exists():
        pytest.skip("Awaiting paired training")
    doc = r.d.read(a.FIT, t.digest(a.FIT))
    assert doc["version"] == a.VERSION and doc["plan"]["source"] == t.provenance()
    assert doc["steps"] == 1440 and doc["examples"] == 23040 and doc["adapters"] == 24
    assert doc["gradient_error"] <= t.audit.GRAD_TOL and doc["error"] <= t.audit.METRIC_TOL
    assert set(doc["checks"]) == {f"{seed}-{branch}" for seed in p.SEEDS for branch in r.LAYERS}
