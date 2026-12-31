"""Tampering with even one loss or gradient must be detected on CPU."""

import json

import numpy as np
import pytest

from atompile import inspection_training as dev
from atompile.fetch import digest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from nanollm.workshop import inspection_audit as audit  # noqa: E402


def test_batch_scale_and_detection():
    n = 80
    rng = np.random.default_rng(96)
    seen = rng.integers(0, 3, (n, 128), dtype=np.uint8)
    prior = dev.r.quantize(rng.normal(size=(n, 48)))
    hazard = dev.r.quantize(rng.normal(size=(n, 48, 128)))
    lost = (rng.random(hazard.shape) < 0.2) & (seen[:, None] > 0)
    gain = (rng.random(hazard.shape) < 0.3) & (seen[:, None] == 0)
    strict, teach = dev.teaching(lost, gain)
    bank = dev.Inputs((), seen, prior, hazard, lost, strict, teach, {})
    cfg = dev.p.settings()["optimizer"]
    raw, base = rng.normal(size=(2, n, 176)).astype(np.float32)
    idx = rng.permutation(n)
    chunks = [
        audit.a.replay(bank, idx[j : j + 16], raw[j : j + 16], base[j : j + 16], cfg, "supervised")
        for j in range(0, n, 16)
    ]
    values, grad = (np.concatenate(x) for x in zip(*chunks, strict=True))

    def verify():
        return audit.verify_epoch((idx, grad, values, raw, base), bank, "supervised", cfg, None)

    delta, error = verify()
    assert delta < 1e-12 and error < 1e-10
    for x in (values, grad):
        old = x[71, 0]
        x[71, 0] = 100
        with pytest.raises(ValueError, match="mismatch"):
            verify()
        x[71, 0] = old
    with pytest.raises(ValueError, match="Unaligned"):
        audit.verify_epoch((idx, grad, values, raw, base), bank, "supervised", cfg, None, block=7)


def test_advertised_size_budget():
    n = dev.p.TRAIN
    stages = 3 * (4 + 6 + 6)
    raw = stages * n * 176 * 2 * 4
    grads = stages * n * 176 * 4
    history = stages * n * (8 * 8 + 8 + 1)
    weights = 3 * 6 * audit.run.fit.PARAMETERS * 4
    final = n * 176 * 4 * 10
    assert raw + 1_000_000 < audit.run.RAW_BYTES
    assert grads + history + weights + final + 1_000_000 < audit.run.FIT_BYTES


def test_certificate_if_available():
    p = dev.p
    if not p.FIT.exists():
        pytest.skip("Await the inspection players")
    d = json.loads(p.FIT.read_bytes())
    assert d["steps"] == 7680 and d["rows"] == 122880 and d["adapters"] == 18
    assert d["error"] <= audit.METRIC_TOL and d["gradient_error"] <= audit.GRAD_TOL
    assert d["plan"]["prompts"] == digest(p.TOKENS)
    assert d["plan"]["inputs"] == digest(p.DEV)
    assert d["plan"]["protocol"] == p.PIN
    assert set(d["checks"]) == {str(k) for k in p.SEEDS}
