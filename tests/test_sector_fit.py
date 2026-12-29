"""Check training/response separation, rule choices and the pre-test lock."""

import numpy as np
import pytest
import torch

from atompile.fetch import atomic_json, digest
from nanollm.posttrain.encode import save
from nanollm.workshop import sector_fit as f


@pytest.fixture(scope="module")
def tables():
    return f.enc.training()[:14], f.observations()[:9]


def test_data(monkeypatch, tables):
    obs, other = tables
    rng = np.random.default_rng(131)
    bits = rng.integers(0, 2, (len(obs), 6, 8), dtype=np.uint8)
    with pytest.raises(ValueError):
        f.Training(obs, bits)
    monkeypatch.setitem(f.data.inputs.settings()["pools"], "train", len(bits))
    train = f.Training(obs, bits)
    assert train.pin == f.fingerprint([obs, bits.tolist()])
    assert np.array_equal(
        np.stack(list(map(f.game.matrix, bits))), f.fit.payoffs(torch.from_numpy(bits)).numpy()
    )
    assert np.array_equal(f.audit.units(bits) / 16, np.stack(list(map(f.game.score, bits))))
    for bad in (bits.astype(np.float32), bits[:9], bits * 2):
        with pytest.raises(ValueError):
            f.Training(obs, bad)
    assert not set(map(f.game.prompt, obs)) & set(map(f.game.prompt, other))
    assert len(f.source()) >= 10


class Tokenizer:
    pad = 9
    revision = "test"

    def single(self, w):
        return ord(w)

    def prompt(self, q):
        return [5, 6]

    def render(self, q):
        return q + "|"

    def encode(self, x):
        return [5, 6, ord(x[-1])]


def test_propose(monkeypatch, tables, tmp_path):
    obs, other = tables
    rng = np.random.default_rng(345)
    n = len(other)
    monkeypatch.setitem(f.data.inputs.settings()["pools"], "train", len(obs))
    monkeypatch.setitem(f.data.inputs.settings()["pools"], "test", n)
    monkeypatch.setattr(f.common, "encoder", lambda _: (Tokenizer(), "fake"))
    monkeypatch.setattr(f.data, "TRAIN", tmp_path / "train.json")
    monkeypatch.setattr(f.data, "FIT", tmp_path / "fit.json")
    monkeypatch.setattr(f.data, "CHOICES", tmp_path / "answers.json")
    atomic_json(f.data.TRAIN, dict(training=True))
    rows = f.Training(obs, rng.integers(0, 2, (len(obs), 6, 8), dtype=np.uint8))
    rules = f.game.Rules(obs, rows.labels)
    atomic_json(
        f.data.FIT, dict(run=dict(games=rows.pin, source=f.source()), ridge=rules.weights.tolist())
    )
    frozen = f.request(other)
    for mode in f.game.MODES:
        _, _, plan = f.enc.prepare(other, None, mode)
        z = {"base": torch.zeros(n, 14)}
        z["base"][:, 8] = -0.25
        for seed in f.seeds():
            for role in f.fit.POLICIES:
                key = f.fit.name(seed, role)
                z[key] = torch.zeros(n, 8 if role == "tester" else 6)
                if role != "tester":
                    z[key][:, 0 if mode == "ordered" else 3] = 1.0
        path = tmp_path / (mode + ".safetensors")
        save(z, path)
        atomic_json(
            tmp_path / (mode + ".json"), dict(**frozen, scores=digest(path), prefix=dict(plan=plan))
        )
    doc = f.proposals(tmp_path, rows, other, None)
    assert doc["controls"] == rules.controls(other)
    assert doc["ordered"]["choices"]["2731503-tester"] == [2] * n
    assert doc["relabelled"]["choices"]["2731505-direct"] == [3] * n
    assert doc["ordered"]["choices"]["2731504-league"] == [0] * n
    atomic_json(f.data.CHOICES, doc)
    f.data.seal("test", digest(f.data.CHOICES))
    doc["ordered"]["choices"]["2731503-tester"][0] = 8
    atomic_json(f.data.CHOICES, doc)
    with pytest.raises(ValueError, match="Incomplete"):
        f.data.seal("test", digest(f.data.CHOICES))
    with pytest.raises(ValueError, match="Unmatched"):
        f.proposals(tmp_path, rows, list(reversed(other)), None)
    rows.labels[0, 1, 2] ^= 1
    with pytest.raises(ValueError, match="training"):
        f.proposals(tmp_path, rows, other, None)
