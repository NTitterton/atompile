"""Alter one digit or one trace entry to check derivative and score validation."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
from nanollm.workshop import brake_audit as a  # noqa: E402

p = a.p


def test_grouped_replay_and_alterations():
    n = 96
    assert n % p.GROUP == 0
    cfg = p.hyperparameters(p.settings())
    rng = np.random.default_rng(172)
    idx = rng.permutation(n)
    bank = rng.integers(0, p.DIVISOR + 1, size=(n, 16, 16))
    z = rng.normal(size=(n, 64)).astype(np.float32)
    base = rng.normal(size=(n, 64)).astype(np.float32)
    actual = []
    for step in range(n // p.GROUP):
        sl = slice(step * p.GROUP, (step + 1) * p.GROUP)
        actual.append(a.a.replay(bank, idx[sl], z[sl], base[sl], cfg, "supervised"))
    metrics, grad = [np.concatenate(x) for x in zip(*actual, strict=True)]
    data = idx, grad, metrics, z, base
    assert a.verify_epoch(data, bank, "supervised", cfg, None) == (0, 0)
    for table in (grad, metrics, z):
        changed = table[3, 4].copy()
        table[3, 4] += 0.3
        with pytest.raises(ValueError):
            a.verify_epoch(data, bank, "supervised", cfg, None)
        table[3, 4] = changed
    with pytest.raises(ValueError):
        a.verify_epoch(data, bank, "supervised", cfg, None, block=12)


def test_training_receipt():
    if not p.FIT.exists():
        pytest.skip("Awaiting training run")
    note = p.d.read(p.FIT, a.digest(p.FIT))
    assert note["version"] == "brake-fit-1"
    assert note["adapters"] == 18
    assert (note["rows"], note["steps"]) == (80640, 5040)
    assert note["gradient_error"] <= a.GRAD_TOL and note["error"] <= a.METRIC_TOL
    assert note["plan"]["source"] == a.run.source()
    assert note["plan"]["optimizer"] == p.hyperparameters(p.settings())
    assert set(note["checks"]) == {str(k) for k in p.SEEDS}
    assert all(
        note["run"]["seeds"][k]["supervised"]["result"] == v["reference"]
        for k, v in note["checks"].items()
    )
