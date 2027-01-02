"""Keep all projection directories separate and check stored and live decisions."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import integrity
from atompile import reward_release as layout
from scripts.workshop import try_reward_players as cli

p, c, api = layout.p, layout.c, layout.api


def test_layout(tmp_path):
    names = set(layout.files(Path("reports"))) | {"example.json", "architecture.json"}
    for key in layout.KEYS:
        path = layout.weights(tmp_path, key)
        assert path.relative_to(tmp_path).parts == (*key.split("-"), "adapter_model.safetensors")
        names.add(str(path.relative_to(tmp_path)))
        names.add(str(path.with_name("adapter_config.json").relative_to(tmp_path)))
    for j in layout.GROUPS:
        names.add(str(layout.logits(tmp_path, j).relative_to(tmp_path)))
    assert integrity.head_files(integrity.REWARD_PLAYERS) == names
    assert len(names) == 75 and layout.PREDICTIONS == 9120
    for bad in ("designer-fixed-27010171", "inspector-league-27010171", "../unknown"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, bad)
    with pytest.raises(ValueError):
        layout.logits(tmp_path, 2)


@pytest.mark.parametrize(
    "args",
    [
        ["--role", "inspector"],
        ["--index", "480"],
        ["--drawing", "X00Y002311200000"],
        ["--live", "--policy", "league", "--role", "inspector"],
        ["--index", "1", "--drawing", "X00Y002311200000", "--live"],
        ["--policy", "base", "--seed", "27010171"],
    ],
)
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        cli.main(args)


def test_stored_cli_uses_no_gpu(monkeypatch, capsys):
    def retrieve(folder, i, policy, seed, sha256=None):
        assert i == 479 and policy == "fine_league" and seed is None
        return dict(id=i)

    monkeypatch.setattr(layout, "recorded", retrieve)
    cli.main(["--index", "479"])
    assert json.loads(capsys.readouterr().out) == dict(mode="stored", id=479)


def test_simulated_inference(monkeypatch, tmp_path):
    import torch

    from nanollm.workshop import reward_duel as live
    from nanollm.workshop import reward_package as pkg

    train = json.loads(p.d.PLAN.read_bytes())["drafts"]["train"]
    test = json.loads(layout.r.QUESTIONS.read_bytes())["drawings"]
    rows = dict(train=train, test=test)
    rng = np.random.default_rng(3111)
    values = {k: rng.normal(size=(480, 32)).astype(np.float32) for k in ("base", *layout.KEYS)}
    stored = {k: [v[:240].copy(), v[240:].copy()] for k, v in values.items() if k in c.PLAYERS}
    policies, _ = c.decisions({k: values[k] for k in c.PLAYERS})
    answers = {
        k: [p.d.ACTIONS[c.decoder.winner(x)] for x in series] for k, series in policies.items()
    }
    decisions = dict(choices=answers, policies=policies)
    parent = dict(plan=dict(tokenizer="tok"))
    files = {k: (k.split("-")[0], k, k) for k in values if k != "base"}
    monkeypatch.setattr(pkg, "verify", lambda *_: dict(sha256="x"))
    monkeypatch.setattr(layout, "drawings", lambda *_: rows)
    monkeypatch.setattr(layout, "snapshots", lambda *_: (parent, {}))
    monkeypatch.setattr(layout, "read", lambda *_: decisions)
    monkeypatch.setattr(layout, "paths", lambda *_: files)
    monkeypatch.setattr(
        layout, "scores", lambda folder, j: {key: v[j] for key, v in stored.items()}
    )
    monkeypatch.setattr(
        live.enc.common, "encoder", lambda *_: (SimpleNamespace(revision=p.REVISION), "tok")
    )

    def encode(codec, words, spec, *, exhaustive):
        assert exhaustive
        ids = [test.index(w) if w in test else 0 for w in words]
        return SimpleNamespace(ids=torch.tensor(ids), lengths=torch.zeros(len(ids), 16))

    monkeypatch.setattr(live.enc, "batch", encode)
    monkeypatch.setattr(live.run.cache, "prefill", lambda net, ids, check, batch: ids)
    monkeypatch.setattr(live.enc.prefix, "validate", lambda *_: None)
    monkeypatch.setattr(live.run.blocks, "Guard", lambda **kw: nullcontext(lambda **kw: None))
    monkeypatch.setattr(live.run.blocks, "Weights", lambda *_: None)
    monkeypatch.setattr(live.run.backbone, "checkpoint", lambda *_: None)
    monkeypatch.setattr(torch, "manual_seed", lambda *_: None)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    monkeypatch.setattr(live.players.shared, "zero", lambda player: setattr(player, "name", "base"))

    def restore(path, pin, player):
        assert path == pin
        player.name = pin

    monkeypatch.setattr(live.run.prior, "restore", restore)

    class Model:
        def __call__(self, items, positions):
            assert positions.shape == (len(items), 16)
            return torch.from_numpy(values[self.name][items.numpy()])

    monkeypatch.setattr(live.run, "Player", lambda *_: Model())

    for key in api.POLICIES:
        for i in (0, 239, 240, 479):
            result = live.predict(tmp_path, tmp_path, i=i, policy=key)
            assert result["id"] == api.m.ident("test", i) and result["contexts"] == 16
            if key != "base":
                assert result["answer"] == answers[key][i]
    inspector = live.predict(tmp_path, tmp_path, i=211, policy="coarse_fixed", role="inspector")
    assert inspector["opening"] in range(16) and not inspector["filed_designer"]
    stored["base"][1][239, 3] += 1
    with pytest.raises(ValueError, match="Saved and live"):
        live.predict(tmp_path, tmp_path, i=479)

    def bad(*args):
        raise AssertionError("No score lookup on custom drawings")

    monkeypatch.setattr(layout, "scores", bad)
    assert live.predict(tmp_path, tmp_path, drawing="X00Y002311200000")["id"] is None


def test_known_model():
    from nanollm.workshop import reward_package as pkg

    if not pkg.AUDIT.exists():
        pytest.skip("Pending model release")
    exported = layout.read(pkg.EXPORT)
    audit = layout.read(pkg.AUDIT)
    assert set(exported["adapters"]) == set(audit["operators"]) == set(api.KEYS)
    assert len(set(exported["adapters"].values())) == 30
    assert audit["recovery"]["logits"] == 291840
    assert audit["model"] == exported["model"]
