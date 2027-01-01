"""Exercise both branches and their checkpoint paths on a synthetic repair game."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from nanollm.workshop import support_audit as audit  # noqa: E402

run = audit.run
p = run.p


class Linear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.delta = torch.nn.Parameter(torch.zeros(20))

    def forward(self, x, pos):
        assert pos.shape == (len(x), 5)
        return x + self.delta

    def trained(self):
        return [self.delta]

    def weights(self):
        return {"change": self.delta.detach().clone()}

    @torch.no_grad()
    def use(self, values):
        self.delta.copy_(values["change"])


def test_three_phases(tmp_path):
    seed = p.SEEDS[1]
    n = 48
    rng = np.random.default_rng(12032)
    bank = run.cpu.Bank(rng.normal(size=(n, 4)), rng.normal(size=(n, 4, 4)))
    menu = run.game.tensors(bank, "cpu")
    states = run.fit.States(
        torch.tensor(rng.normal(size=(n, 20)), dtype=torch.float32),
        torch.zeros((n, 5), dtype=torch.long),
    )
    base = Linear()

    def check():
        return True

    neutral = run.final(base, states, check)
    root = tmp_path / "stages"
    raw = tmp_path / "raw"
    root.mkdir()
    raw.mkdir()
    cfg = p.settings()["optimizer"]
    anchors = None
    teacher = None
    for phase in p.STAGES:
        models = Linear(), Linear()
        if teacher is not None:
            run.load_pair(run.folder(root, seed, "supervised"), teacher, models)
        args = (
            root,
            raw,
            {"protocol": "mock"},
            seed,
            phase,
            models,
            states,
            menu,
            base,
            check,
            cfg,
            anchors,
        )
        record = run.train_phase(*args)
        assert base.delta.grad is None and torch.count_nonzero(base.delta) == 0
        scores = run.score_pair(models, states, check)
        assert torch.count_nonzero(models[0].delta[4:]) == 0
        assert torch.count_nonzero(models[1].delta[:4]) == 0
        assert torch.count_nonzero(models[0].delta[:4]) == 4
        assert torch.count_nonzero(models[1].delta[4:]) == 16
        for player in models:
            player.use({"change": torch.zeros(20)})
        assert record == run.train_phase(*args)
        assert torch.equal(run.score_pair(models, states, check), scores)
        home = run.folder(root, seed, phase)
        history = audit.read(home / "history.safetensors")
        path = run.folder(raw, seed, phase).with_suffix(".safetensors")
        values = audit.read(path)
        for e, item in enumerate(record["history"]):
            inputs = audit.load_epoch(history, values, seed, phase, e, item, n)
            assert np.array_equal(inputs[4], neutral.numpy()[inputs[0]])
            frozen = None if anchors is None else tuple(x.numpy() for x in anchors)
            audit.verify_epoch(inputs, bank, phase, cfg, frozen)
        if phase == "supervised":
            teacher = record
            anchors = scores, neutral
    assert audit.consistency(root, raw, seed, cfg) == teacher["result"]
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Damaged"):
        run.train_phase(*args)


def test_boundaries(tmp_path):
    with pytest.raises(ValueError):
        run.storage(tmp_path, tmp_path, 1, 1)
    with pytest.raises(ValueError):
        run.folder(tmp_path, 1, "fixed")
    with pytest.raises(ValueError):
        run.split_trace({}, 16)
    with pytest.raises(ValueError):
        run.final(Linear(), run.fit.States(torch.zeros(3, 20), torch.zeros(3, 5)), lambda: True)
    with pytest.raises(ValueError):
        run.combine(torch.ones(3, 20), torch.ones(4, 20))


def test_readout_positions(monkeypatch):
    class Probe:
        layer = rotary = None

        def score(self, hidden):
            return torch.arange(5 * 14).reshape(5, 14).expand(len(hidden), 5, 14).float()

    monkeypatch.setattr(run.fit.fit.head, "suffix", lambda layer, rotary, h, pos: h)
    pos = torch.zeros((8, 5), dtype=torch.long)
    h = torch.zeros((8, 7, 2))
    z = run.Player.forward(Probe(), h, pos)
    assert (
        z.tolist()
        == [[0, 1, 2, 3, 20, 21, 22, 23, 34, 35, 36, 37, 48, 49, 50, 51, 62, 63, 64, 65]] * 8
    )
    assert run.combine(z + 100, z).tolist() == [[100, 101, 102, 103] + z[0, 4:].tolist()] * 8
    with pytest.raises(ValueError):
        run.Player.forward(Probe(), h, pos[:, :4])
    with pytest.raises(ValueError):
        run.readout(torch.zeros(8, 4, 14))
