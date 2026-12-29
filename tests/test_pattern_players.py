"""Exercise inference in order, the blind archive and its integrity checks."""

import gzip

import pytest
import torch

from nanollm.workshop import pattern_players as p


def test_run(monkeypatch):
    class Mock:
        def __init__(self, net, codec):
            self.value = 0

        def use(self, v):
            self.value = v

        def __call__(self, x, positions):
            return x + self.value

    calls = []

    def loader(seed, role):
        calls.append(p.a.label(seed, role))
        return len(calls)

    monkeypatch.setattr(p.r, "Player", Mock)
    x = torch.arange(32 * 72, dtype=torch.float32).reshape(32, 72)
    states = p.fit.States(x, torch.zeros(32, 17, dtype=torch.long))
    z = p.play(None, None, states, lambda **k: None, loader)
    assert calls == list(p.choices.PLAYERS[1:])
    torch.testing.assert_close(z["base"], x)
    for i, key in enumerate(calls, 1):
        want = x[:, 64:] if key in p.a.TESTERS else x[:, :64]
        torch.testing.assert_close(z[key], want + i)


def test_unsigned_decisions_rejected(tmp_path):
    paths = dict(picks=tmp_path / "commit.json", logits=tmp_path / "raw.json.gz")
    data = {"base": [1.0, 2.0]}
    note = dict(payload=p.t.a.stamp(data))
    p.record(note, data, False, **paths)
    p.record(note, data, True, **paths)
    assert p.read_logits(paths["logits"]) == data
    with pytest.raises(ValueError):
        p.record(note, {}, True, **paths)
    for payload in (b'{"base": [1.0, 2.0]}', b'{"a":1,"a":1}', b"{}"):
        paths["logits"].write_bytes(gzip.compress(payload))
        with pytest.raises(ValueError):
            p.record(note, data, True, **paths)


def test_compressed_size(monkeypatch, tmp_path):
    dest = tmp_path / "lg.gz"
    monkeypatch.setattr(p, "LIMIT", 100)
    dest.write_bytes(gzip.compress(b"0" * 300))
    with pytest.raises(ValueError):
        p.read_logits(dest)
    path = tmp_path / "link"
    path.symlink_to(dest)
    with pytest.raises(ValueError):
        p.read_logits(path)
