"""Check that changing input scaling is linear and all-pass comparisons stay fair."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
variant = pytest.importorskip("nanollm.posttrain.turn_variation", exc_type=ModuleNotFoundError)
policy = variant.policy


def sample():
    g = policy.generator(21, 3)
    h = 7.0 + torch.randn(50, 2880, generator=g)
    n = torch.randn(50, 75, generator=g)
    return policy.Inputs(h, n, torch.ones(50), torch.zeros(50))


def test_projection_is_fitted_once_and_absorbed_without_bias():
    x = sample()
    p = variant.Projection.fit(x)
    cfg = json.loads(Path("configs/full-policy.json").read_bytes())
    base = p.share(x)
    assert 0.96 < p.mean_share <= base < 0.995
    for power, target in ((0, base), (0.5, 0.5), (1, 1 - base)):
        z = p.inputs(x, power)
        assert torch.equal(x.native, z.native)
        assert torch.equal(x.other_log_z, z.other_log_z)
        assert z.native.data_ptr() == x.native.data_ptr()
        assert p.share(z) == pytest.approx(target, abs=1e-6)
        model = policy.initialize(cfg, 617, z.scale())
        with torch.no_grad():
            model.B.normal_(0, 0.15, generator=policy.generator(38, 1))
        folded = p.fold(model, power)
        prediction = x.native + x.hidden @ folded["A"].T @ folded["B"].T
        assert torch.allclose(prediction, z.logits(model), rtol=0, atol=4e-5)
    with pytest.raises(ValueError):
        p.map(x.hidden, 2)


def test_robust_priority_and_ties():
    d = np.zeros((2, 75, 4))
    p = np.zeros_like(d, dtype=bool)
    d[:, 1, :3] = 1.0
    d[:, 3, :] = 0.8
    p[:, 0, :] = True
    p[:, 1, :3] = True
    p[:, 3, :] = True
    idx = torch.tensor([0, 1])
    a = torch.tensor([[0, 0, 1, 3], [3, 1, 0, 0]])
    b = torch.tensor([[1, 3, 2, 3], [3, 0, 3, 0]])
    standard = policy.Outcomes(d)
    priority = variant.Priority(d, p)
    v, w = standard.match(idx, a, b), priority.match(idx, a, b)
    assert v[0, 0] < 0 and w[0, 0] == 1
    assert w[0, 1] == v[0, 1] and w[0, 2] == v[0, 2]
    assert torch.equal(w, -priority.match(idx, b, a))
    assert torch.equal(priority.utility[:, 0], torch.ones(2))
    assert variant.constants(standard, p) == dict(
        training_mean=3, training_pass=0, training_utility=3
    )
    with pytest.raises(ValueError):
        variant.Priority(d, ~p)
