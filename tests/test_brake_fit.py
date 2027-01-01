"""Run a full training, checkpoint and loss replay cycle with synthetic scores."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import brake_audit as audit  # noqa: E402

run = audit.run
p = run.p


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(32))

    def forward(self, x, position):
        assert position.shape == (len(x), 16)
        return x + self.delta

    def trained(self):
        return [self.delta]

    def weights(self):
        return {"delta": self.delta.detach().cpu()}

    @torch.no_grad()
    def use(self, values):
        self.delta.copy_(values["delta"])


def synthetic(n):
    rng = np.random.default_rng(731)
    bank = rng.integers(0, p.DIVISOR, size=(n, 16, 16))
    states = run.fit.States(
        torch.tensor(rng.normal(size=(n, 32)), dtype=torch.float32), torch.arange(16).expand(n, 16)
    )
    return bank, states


def test_small_branches(tmp_path, monkeypatch):
    cfg = p.hyperparameters(p.settings())
    cfg.update(supervised_epochs=2, game_epochs=2)
    n = 64
    seed = p.SEEDS[0]
    monkeypatch.setattr(p, "TRAIN", n)
    monkeypatch.setattr(audit, "adapters", lambda home: None)
    bank, states = synthetic(n)
    table = run.game.tensors(bank, "cpu")
    root, scores = tmp_path / "models", tmp_path / "scores"
    root.mkdir()
    scores.mkdir()
    dummy = Probe()

    def check():
        return True

    neutral = run.final(dummy, states, check)
    players = (Probe(), Probe())
    anchors = None
    job = {"id": "synthetic"}
    stage = {}
    for name in p.STAGES:
        if anchors:
            run.load_pair(run.folder(root, seed, "supervised"), stage["supervised"], players)
        params = (root, scores, job, seed, name, players, states, table, dummy, check, cfg, anchors)
        item = run.train_phase(*params)
        stage[name] = item
        assert item == run.train_phase(*params)
        assert len(item["history"]) == 2
        a = None if anchors is None else tuple(v.numpy() for v in anchors)
        result, final = audit.inspect_phase(bank, root, scores, job, seed, name, item, cfg, a)
        assert result["rows"] == 128 and result["steps"] == 8
        assert result["error"] < 1e-10 and result["gradient_error"] < 2e-9
        assert final.shape == (64, 64)
        assert all(q.delta.count_nonzero() for q in players)
        assert not dummy.delta.count_nonzero() and dummy.delta.grad is None
        if name == "supervised":
            anchors = torch.from_numpy(final), neutral
    assert audit.consistency(root, scores, seed, cfg) == stage["supervised"]["result"]
    assert stage["fixed"]["adapters"] != stage["league"]["adapters"]
    run.folder(scores, seed, "fixed").with_suffix(".safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        run.train_phase(
            root, scores, job, seed, "fixed", players, states, table, dummy, check, cfg, anchors
        )


def test_final_repeating_group():
    sizes = []

    class Recording(Probe):
        def forward(self, x, position):
            sizes.append(len(x))
            return super().forward(x, position)

    _, states = synthetic(120)
    logits = run.final(Recording(), states, lambda: None, "designer")
    assert logits.shape == (120, 32)
    assert sizes == [16] * 7 + [8]
    for n in [1, 8, 119]:
        with pytest.raises(ValueError):
            run.final(Recording(), synthetic(n)[1], lambda: None)
    with pytest.raises(ValueError):
        run.final(Recording(), states, lambda: None, "teacher")


def test_projection_indices(monkeypatch):
    class Tokens:
        layer = rotary = None

        def score(self, hidden):
            return torch.arange(14).expand(*hidden.shape[:2], 14).float()

    monkeypatch.setattr(run.fit.fit.head, "suffix", lambda layer, rotary, h, pos: h)
    h = torch.zeros(3, 16, 9)
    assert run.Player.forward(Tokens(), h, torch.zeros((3, 16))).tolist() == [[6.0, 7.0] * 16] * 3
    with pytest.raises(ValueError):
        run.Player.forward(Tokens(), h, torch.zeros((3, 15)))


def test_resources_and_sources(tmp_path):
    assert run.source()[run.__name__]
    with pytest.raises(ValueError):
        run.storage(tmp_path, tmp_path / "scores", 1, 1)
    with pytest.raises(ValueError):
        run.split_trace({})
    with pytest.raises(ValueError):
        run.folder(tmp_path, 0, "league")
    assert run.WIDTH == 64 and run.fit.PARAMETERS == 331776
    assert len(p.SEEDS) * p.TRAIN * (6 + 4 + 4) * 2 * run.WIDTH * 4 < run.RAW_BYTES
