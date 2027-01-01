"""Check replayed derivatives and all three checkpoints without a foundation model."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import bridge_audit as audit  # noqa: E402

run = audit.run
p = run.p


class Projection(torch.nn.Module):
    def __init__(self, net=None, codec=None):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros((6, 6)))

    def forward(self, hidden, positions):
        assert positions.shape == (len(hidden), 2)
        return hidden + hidden @ self.delta

    def trained(self):
        return [self.delta]

    def weights(self):
        return {"delta": self.delta.detach().clone()}

    @torch.no_grad()
    def use(self, data):
        self.delta.copy_(data["delta"])


def inputs():
    rng = np.random.default_rng(202179)
    states = run.fit.States(
        torch.tensor(rng.normal(size=(p.CONTEXTS, 6)), dtype=torch.float32),
        torch.zeros((p.CONTEXTS, 2), dtype=torch.long),
    )
    raw = rng.integers(-p.UNIT, p.UNIT, (129, 4))
    bank = p.Bank(
        rng.integers(p.ACTIVE, size=(129, p.WEIGHTS)),
        raw + rng.integers(-p.UNIT, p.UNIT, raw.shape),
        raw,
    )
    return states, bank


def check():
    pass


def test_exact_chain_rule():
    states, _ = inputs()
    models = Projection(), Projection()
    z = run.score_pair(models, states, check)
    assert torch.equal(z, states.x)
    g = z.roll(1, 0)
    run.accumulate(models, states, z, g, check)
    # Product rule for the two disjoint projections in a single dense operation.
    expected = states.x.T.double() @ g.double()
    a, b = (m.delta.grad for m in models)
    assert not a[:, 2:].any()
    assert not b[:, :2].any()
    torch.testing.assert_close((a + b).double(), expected, rtol=2e-5, atol=8e-5)
    z[-1, 0] += 0.125
    with pytest.raises(ValueError, match="Replay changed"):
        run.accumulate(models, states, z, g, check)


def test_three_phase_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "Player", Projection)
    states, bank = inputs()
    seed = p.SEEDS[2]
    cfg = dict(p.settings()["optimizer"], supervised_epochs=2, game_epochs=2)
    root, scores = tmp_path / "output", tmp_path / "scores"
    root.mkdir()
    scores.mkdir()
    job = {"protocol": "trial"}
    args = (root, scores, job, seed, None, None, states, bank, states.x, check, cfg)
    receipts = run.stages(*args)
    assert receipts == run.stages(*args)
    teacher = None
    final = []
    for phase in p.STAGES:
        home = run.folder(root, seed, phase)
        path = run.folder(scores, seed, phase).with_suffix(".safetensors")
        models = Projection(), Projection()
        run.load_pair(home, receipts[phase], models)
        z = run.score_pair(models, states, check)
        assert torch.equal(z, audit.read(home / "result.safetensors")["pair"])
        assert not torch.equal(z, states.x)
        assert not models[0].delta[:, 2:].any()
        assert not models[1].delta[:, :2].any()
        info = audit.review(
            bank,
            states.x.numpy(),
            cfg,
            seed,
            phase,
            audit.read(home / "history.safetensors"),
            audit.read(path),
            receipts[phase]["history"],
            teacher,
        )
        assert info["examples"] == 256
        if teacher is None:
            teacher = z.numpy()
        final.append(z)
    assert len({z.numpy().tobytes() for z in final}) == 3
    assert [e["order"] for e in receipts["fixed"]["history"]] == [
        e["order"] for e in receipts["league"]["history"]
    ]
    with pytest.raises(ValueError, match="Mismatched"):
        run.stages(*args[:2], {"protocol": "changed"}, *args[3:])
    (home / "design.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged"):
        run.stages(*args)


def test_readout_validation():
    states, _ = inputs()
    z = states.x
    with pytest.raises(ValueError, match="full"):
        run.batches(z[:-1])
    with pytest.raises(ValueError, match="scores"):
        run.read(lambda args: args[0].double(), states, check)
    with pytest.raises(ValueError, match="derivatives"):
        run.accumulate((Projection(), Projection()), states, z, z[:-1], check)
    with pytest.raises(ValueError, match="derivatives"):
        run.accumulate((Projection(), Projection()), states, z, z.clone().requires_grad_(), check)
    with pytest.raises(ValueError, match="player"):
        run.folder(None, p.SEEDS[0], "invalid")
