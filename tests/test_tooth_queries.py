"""Detect tokenizer, prompt and model changes on the forecast path."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("tokenizers")

from nanollm.workshop import tooth_grades as g  # noqa: E402


class Tokens:
    revision = g.p.REVISION
    pad = 0

    def render(self, x):
        return x

    def encode(self, text):
        return [1 + ord(ch) for ch in text]

    def single(self, x):
        return self.encode(x)[0]


def test_digit_boundaries():
    n = g.task.N
    rows = [(f"q{j}", [f" {i}=" for i in range(16)]) for j in range(n)]
    result = g.inputs(Tokens(), rows, True)
    assert result.ids.shape == (n, 384) and result.lengths.shape == (n, 16)
    assert result.ids[0, result.lengths[0, 0]] == ord("=") + 1
    with pytest.raises(ValueError):
        g.inputs(Tokens(), rows[:-1], True)

    class Wrong(Tokens):
        def single(self, x):
            return 1 if x == "0" else 3

    with pytest.raises(ValueError, match="Digit"):
        g.inputs(Wrong(), rows, True)
    rows[-1] = rows[0]
    with pytest.raises(ValueError, match="Duplicate"):
        g.inputs(Tokens(), rows, True)


def test_repeat_freezes_prefix_and_readouts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    e = g.engine
    n = 32

    class Player:
        adjustment = 0.0

        def __call__(self, z, indices):
            return z + self.adjustment

    def fake(net, tokens, plan, check):
        states = e.run.fit.States(tokens.ids, tokens.lengths)
        return states, dict(plan=plan, sha256="c" * 64)

    def restore(source, pin, player):
        player.adjustment = 3.0

    t = SimpleNamespace(
        ids=torch.arange(n * 32, dtype=torch.float32).reshape(n, 32), lengths=torch.arange(n)
    )
    layout = dict(tokens=dict(rows=n))
    monkeypatch.setattr(e.enc.common, "features", fake)
    monkeypatch.setattr(e.trained.shared, "zero", lambda p: setattr(p, "adjustment", 0.0))
    monkeypatch.setattr(e.run.prior, "restore", restore)
    job = dict(weights={"designer-probe": "a" * 64})
    names = ["base", "designer-probe"]
    params = (
        tmp_path,
        job,
        [layout],
        names,
        {"designer-probe": ("designer", None, "a" * 64)},
        (t, layout),
        0,
    )
    model = Player()

    def check():
        return True

    e.league.ensure(tmp_path / "plan.json", job, verify=False)
    for reverse in (False, False, True, True):
        e.evaluate(*params, reverse, None, model, check)
    records, checks = e.collect(tmp_path, job, [layout], names)
    values = e.paired.verify(job, [layout], names, records, checks)
    assert (values["base"] == t.ids.numpy()).all()
    assert (values["designer-probe"] == t.ids.numpy() + 3).all()
    e.paths(tmp_path, 0, True)[0].write_bytes(b"invalid")
    with pytest.raises(ValueError):
        e.evaluate(*params, True, None, model, check)
