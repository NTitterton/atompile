"""Verify tensor traversal, atomic resume, and score replay without a checkpoint."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
from nanollm.workshop import eight_moves as g  # noqa: E402

v, e = g.spec, g.e


class Rows:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def take(self, key):
        return (torch.arange(self.n, dtype=torch.float32)[key],)


def test_eight_final_batches_never_change_membership():
    orders = []

    def model(q):
        orders.append(tuple(q.tolist()))
        return q[:, None].repeat(1, 32)

    first = g.replay(model, Rows(120), lambda: None, False)
    second = g.replay(model, Rows(120), lambda: None, True)
    assert torch.equal(first, second)
    assert len(orders) == 16 and orders[:8] == orders[8:][::-1]
    assert len(orders[7]) == 8 and orders[7][-1] == 119
    assert torch.equal(first[:, 0], torch.arange(120, dtype=torch.float32))
    with pytest.raises(ValueError):
        g.replay(model, Rows(128), lambda: None, True)
    with pytest.raises(ValueError):
        g.replay(lambda t: model(t)[:, 1:], Rows(120), lambda: None, False)


def test_replay_resume_and_changed_inputs(tmp_path, monkeypatch):
    calls = []
    net = object()

    class Player:
        def __init__(self):
            self.state = None

        def __call__(self, rows):
            return rows[:, None].repeat(1, 32) + self.state

    player = Player()
    names = v.DESIGNERS

    def zero(player):
        player.state = 0

    def restore(i, sha, player):
        player.state = i

    def features(net, tokens, plan, check):
        calls.append(plan)
        return Rows(120), dict(plan=plan, sha256="2" * 64)

    monkeypatch.setattr(g.trained.shared, "zero", zero)
    monkeypatch.setattr(g.run.prior, "restore", restore)
    monkeypatch.setattr(g.enc.common, "features", features)
    job = {"protocol": e.PIN}
    files = {k: ("designer", i, None) for i, k in enumerate(names)}

    def call(reverse, stamp="1" * 64):
        return g.evaluate_group(
            tmp_path,
            "0-shared",
            job,
            (None, dict(drafts=stamp)),
            net,
            player,
            files,
            lambda: None,
            reverse,
        )

    raw = call(False)
    assert raw == call(True) == call(False) == call(True)
    assert len(calls) == 2
    x = v.unpack(raw)
    for i, k in enumerate(names):
        np.testing.assert_array_equal(x[k][:, 30], np.arange(120) + i)
    with pytest.raises(ValueError, match="resume"):
        call(True, "3" * 64)
    path, note = g.paths(tmp_path, "0-shared", False)
    assert path.stat().st_size < g.BLOCK and note.stat().st_size < 50_000
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="plan"):
        call(False)


def test_published_choices_when_present():
    if not e.ANSWERS.exists():
        assert not e.TAPE.exists()
        return
    doc, _ = v.locked(g.digest(e.ANSWERS), deep=True)
    assert doc["scores"] == 1382400 and doc["questions"] == 4320
