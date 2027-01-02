"""Keep the question, padding, token order within each marker and player weights fixed."""

import pytest
import torch

from nanollm.workshop import compact_choices as trial


def test_restore_without_changing_inference():
    p = trial.p
    x = torch.arange(4 * p.WIDTH * 5).reshape(4, p.WIDTH, 5)
    original = x.clone()
    for v in trial.study.s.VIEWS:
        if v != "reversed":
            assert trial.restored(x, v) is x
    y = trial.restored(x, "reversed")
    assert torch.equal(x, original)
    assert torch.equal(x[:, : p.BASE], y[:, : p.BASE]) and torch.equal(
        x[:, p.USED :], y[:, p.USED :]
    )
    for i in range(p.COLS):
        k = p.BASE + i * p.STRIDE
        j = p.BASE + (p.COLS - i - 1) * p.STRIDE
        assert torch.equal(x[:, k : k + p.STRIDE], y[:, j : j + p.STRIDE])
    assert torch.equal(x, trial.restored(y, "reversed"))
    with pytest.raises(ValueError):
        trial.restored(x[:, :-1], "reversed")
    with pytest.raises(ValueError):
        trial.restored(x, "rotated")


def test_check_runtime_before_opening_any_weights(monkeypatch):
    monkeypatch.setattr(trial.probe, "source", lambda: dict(kernel=1))
    monkeypatch.setattr(trial.study, "require", lambda *a: dict(kernel=2))
    with pytest.raises(ValueError, match="runtime"):
        trial.setup(None, None, "a", "b")
