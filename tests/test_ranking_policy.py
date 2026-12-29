"""Exercise all grouped readouts and enforce train/prediction separation."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from nanollm.workshop import ranking_players as u


class Lookup:
    def __init__(self, *_):
        self.delta = 0

    def use(self, value):
        self.delta = value

    def ratings(self, x, n):
        assert len(x) == 1 and n.shape == (1, 6)
        return x[:, :, 0] + self.delta


def test_grouped(monkeypatch):
    x = torch.arange(7 * 6 * 14, dtype=torch.float32).view(7, 6, 1, 14)
    states = u.fit.States(x, torch.full((7, 6), 1))
    monkeypatch.setattr(u.r, "Player", Lookup)
    seen = []

    def weights(s, k):
        seen.append((s, k))
        return s % 10

    outputs = u.grouped(None, None, states, lambda **_: None, weights)
    assert seen == [(s, k) for s in u.r.seeds() for k in u.fit.POLICIES]
    assert outputs["base"].shape == (7, 6, 10)
    assert torch.equal(outputs["2731503-supervised"], x[:, :, 0, :2] + 3)
    assert torch.equal(outputs["2731504-tester"], x[:, :, 0, 6:] + 4)
    x[0, 0, 0, 3] = float("nan")
    with pytest.raises(ValueError, match="readout"):
        u.grouped(None, None, states, lambda **_: None, weights)


def test_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(u.k, "settings", lambda: dict(original_model=u.original.tape.MODEL))
    file = tmp_path / "fit.json"
    monkeypatch.setattr(u.k, "FIT", file)
    note = dict(
        protocol=u.k.PIN,
        menus=u.r.MENUS,
        source=u.r.source(),
        original=u.digest(u.k.a.FIT),
        views={"plain": {}, "ranked": {}},
    )
    u.atomic_json(file, note)
    first = u.digest(file)
    assert u.sealed(first) == note
    del note["views"]["ranked"]
    u.atomic_json(file, note)
    with pytest.raises(ValueError, match="Publish"):
        u.sealed(first)
    with pytest.raises(ValueError, match="players"):
        u.sealed(u.digest(file))


def test_full_ledger(monkeypatch, tmp_path):
    n = 12
    observations = u.enc.observations("test", u.r.MENUS)[:n]
    training = dict(ridge=u.k.read(u.k.a.FIT)["ridge"], ordinal=[0.0] * 34)
    token = "t"

    def fake(folder, ck, view, obs, training):
        return None, None, dict(view=view, tokens=token)

    monkeypatch.setattr(u, "readers", fake)
    monkeypatch.setattr(u, "sealed", lambda _: training)
    pred = tmp_path / "predict"
    pred.mkdir()
    plan = u.spec(observations, "fit")
    u.atomic_json(pred / "plan.json", plan)
    rng = np.random.default_rng(2)
    for view in u.choices.VIEWS:
        inputs = {}
        for key in u.choices.PLAYERS:
            z = rng.normal(size=(n, 6, 14)).astype(np.float32)
            if view == "original":
                col = (
                    slice(None)
                    if key == "base"
                    else slice(6, None)
                    if key in u.choices.TESTERS
                    else slice(None, 6)
                )
                values = z[:, 0, col]
            else:
                values = u.choices.compress(z, key)
            inputs[key] = torch.from_numpy(values)
        meta, file = u.paths(pred, view)
        u.save(inputs, file)
        prefix = u.enc.expected(fake(None, None, view, None, None)[2])
        u.atomic_json(meta, dict(**plan, prefix=prefix, scores=u.digest(file)))
    args = (tmp_path, None, None, "fit", observations, training)
    note, raw = u.proposals(*args)
    assert note["views"]["plain"]["orders_verified"] == 720 * n
    assert note["views"]["original"]["orders_verified"] == 0
    assert np.all(np.array(note["controls"]["ordinal"]) == 0)
    kwargs = dict(choices_path=tmp_path / "ledger.json", logits=tmp_path / "logits.json.gz")
    u.write(note, raw, False, **kwargs)
    u.write(*u.proposals(*args), True, **kwargs)
    edited = deepcopy(raw)
    edited["plain"]["base"][0][1][0] = 0
    with pytest.raises(ValueError, match="logits"):
        u.write(note, edited, True, **kwargs)
    token = "x"
    with pytest.raises(ValueError, match="Unmatched"):
        u.proposals(*args)
    token = "t"
    u.paths(pred, "original")[1].write_bytes(b"different")
    with pytest.raises(ValueError, match="Unmatched"):
        u.proposals(*args)
