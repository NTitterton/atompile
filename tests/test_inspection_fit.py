"""Exercise the registered optimizer loop without needing checkpoint files."""

import numpy as np
import pytest

from atompile import inspection_training as inputs

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import inspection_fit as run  # noqa: E402


def test_readout_uses_the_legal_digits():
    words = ["0000111122223333", "0123012301230123"]
    ids = torch.as_tensor(run.previous.columns(words))
    out = torch.arange(256, dtype=torch.float32).view(2, 16, 8)
    z = run.paired(out, out + 1000, ids)
    assert z.shape == (2, 176)
    for i, word in enumerate(words):
        for j, d in enumerate(word):
            expected = [out[i, j, v].item() for v in range(4) if v != int(d)]
            assert expected == z[i, 3 * j : 3 * j + 3].tolist()
        assert torch.equal(z[i, 48:], (out[i] + 1000).flatten())
    with pytest.raises(ValueError):
        run.select(z, ids, "designer")


def test_write_tensor_once(tmp_path):
    dst = tmp_path / "pair.safetensors"
    data = {"value": torch.arange(128, dtype=torch.float32)}
    pin = run.write_tensor(dst, data)
    assert pin == run.write_tensor(dst, data)
    with pytest.raises(ValueError):
        run.write_tensor(dst, {"value": data["value"].double()})
    with pytest.raises(ValueError):
        run.write_tensor(dst, {"value": data["value"] + 1})
    assert pin == run.write_tensor(dst, data)
    with pytest.raises(ValueError):
        run.storage(tmp_path, tmp_path, 1, 1)


class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros((16, 8)))

    def forward(self, x, position):
        assert position.shape == (len(x), 16)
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
    obs = rng.integers(0, 3, size=(n, 128), dtype=np.uint8)
    loss = (rng.random((n, 48, 128)) < 0.03) & (obs[:, None] > 0)
    gain = (rng.random(loss.shape) < 0.1) & (obs[:, None] == 0)
    strict, targets = inputs.teaching(loss, gain)
    prior = run.p.r.quantize(rng.normal(size=(n, 48)))
    hazard = run.p.r.quantize(rng.normal(size=(n, 48, 128)))
    words = tuple("0123" * 4 for _ in range(n))
    bank = inputs.Inputs(words, obs, prior, hazard, loss, strict, targets, {})
    table = run.game.tensors(bank, "cpu")
    states = run.fit.States(
        torch.tensor(rng.normal(size=(n, 16, 8)), dtype=torch.float32),
        torch.zeros((n, 16), dtype=torch.long),
    )
    ids = torch.as_tensor(run.previous.columns(words))
    base = Dummy()
    models = Dummy(), Dummy()

    def check():
        return True

    canonical = run.final(base, states, ids, check)
    frozen = teacher = None
    for phase in run.p.PHASES:
        if frozen is not None:
            with torch.no_grad():
                for model, weight in zip(models, frozen, strict=True):
                    model.delta.copy_(weight)
        anchor = None if phase == "supervised" else (teacher, canonical)
        trace, history = run.optimize(
            states, table, ids, models, base, check, seed, phase, cfg, anchors=anchor
        )
        if phase == "supervised":
            teacher = run.score_pair(models, states, ids, check)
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
