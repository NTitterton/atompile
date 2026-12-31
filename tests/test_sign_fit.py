"""Exercise the registered optimizer loop without needing checkpoint files."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import sign_fit as run  # noqa: E402


def test_invalid_order(tmp_path):
    with pytest.raises(ValueError):
        run.folder(tmp_path, run.p.SEEDS[0], "none")
    with pytest.raises(ValueError):
        run.folder(tmp_path, 0, "league")
    with pytest.raises(ValueError):
        run.storage(tmp_path, tmp_path, 1, 1)


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(16))

    def forward(self, x, position):
        assert position.shape == (len(x), 8)
        return x + self.delta

    def trained(self):
        return [self.delta]


def test_training_and_replay(monkeypatch):
    cfg = run.p.settings()["optimizer"].copy()
    cfg.update(supervised_epochs=1, game_epochs=1)
    n = 32
    seed = run.p.SEEDS[0]
    monkeypatch.setattr(run.p, "TRAIN", n)
    rng = np.random.default_rng(195)
    bank = run.cpu.Bank(rng.normal(size=(n, 8)), rng.integers(0, 2, size=(n, 8)).astype(np.float64))
    table = run.game.tensors(bank, "cpu")
    states = run.fit.States(
        torch.tensor(rng.normal(size=(n, 16)), dtype=torch.float32),
        torch.zeros((n, 8), dtype=torch.long),
    )
    base = Dummy()
    models = Dummy(), Dummy()

    def check():
        return True

    canonical = run.final(base, states, check)
    frozen = teacher = None
    for phase in run.p.STAGES:
        if frozen is not None:
            with torch.no_grad():
                for model, weight in zip(models, frozen, strict=True):
                    model.delta.copy_(weight)
        anchor = None if phase == "supervised" else (teacher, canonical)
        trace, history = run.optimize(
            states, table, models, base, check, seed, phase, cfg, anchors=anchor
        )
        if phase == "supervised":
            teacher = run.score_pair(models, states, check)
            frozen = [model.delta.detach().clone() for model in models]
        assert len(history) == 1
        assert not torch.count_nonzero(base.delta)
        assert base.delta.grad is None
        expected = run.p.order(seed, 0, "teach" if phase == "supervised" else "game")
        assert trace["0.order"].tolist() == expected
        raw, neutral = np.split(trace["0.raw"].numpy(), 2, axis=1)
        for j, idx in enumerate(expected):
            sl = slice(j * 16, j * 16 + 16)
            ref = None if anchor is None else tuple(x.numpy()[idx] for x in anchor)
            assert np.array_equal(neutral[sl], canonical.numpy()[idx])
            metrics, grads = run.cpu.replay(
                bank, np.array(idx), raw[sl], neutral[sl], cfg, phase, anchors=ref
            )
            np.testing.assert_allclose(metrics, trace["0.metrics"][sl].numpy(), atol=2e-13, rtol=0)
            np.testing.assert_allclose(grads, trace["0.gradients"][sl].numpy(), atol=1e-10, rtol=0)


def test_singleton_score_is_rejected():
    states = run.fit.States(torch.zeros((1, 16)), torch.zeros((1, 8), dtype=torch.long))
    with pytest.raises(ValueError):
        run.final(Dummy(), states, lambda: True)
    with pytest.raises(ValueError):
        run.split_trace({})


def test_readout_order(monkeypatch):
    class Probe:
        layer = rotary = None

        def score(self, hidden):
            return torch.arange(14).expand(*hidden.shape[:2], 14).float()

    monkeypatch.setattr(run.fit.fit.head, "suffix", lambda layer, rotary, h, pos: h)
    h = torch.zeros((4, 8, 16))
    out = run.Player.forward(Probe(), h, torch.zeros((4, 8)))
    assert out.tolist() == [[6.0, 7.0] * 8] * 4
    with pytest.raises(ValueError):
        run.Player.forward(Probe(), h, torch.zeros((4, 7)))
