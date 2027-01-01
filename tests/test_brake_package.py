"""Check the brake model file list and one-question execution."""

from pathlib import Path

import numpy as np
import pytest

from atompile import brake_release as layout
from atompile import integrity
from scripts.workshop import try_brakes as cli

p, c, api = layout.p, layout.c, layout.api


def test_layout(tmp_path):
    source = set(layout.files(Path("reports")))
    source.update(["architecture.json", "example.json"])
    for role, phase, seed in c.MODELS:
        name = f"{role}-{phase}-{seed}"
        path = layout.weights(tmp_path, name)
        assert path.relative_to(tmp_path).parts == (
            role,
            phase,
            str(seed),
            "adapter_model.safetensors",
        )
        source.add(str(path.relative_to(tmp_path)))
        source.add(str(path.with_name("adapter_config.json").relative_to(tmp_path)))
    for split, j in layout.GROUPS:
        source.add(str(layout.logits(tmp_path, split, j).relative_to(tmp_path)))
    assert integrity.head_files(integrity.BRAKE_PLAYERS) == source
    assert len(source) == 55
    assert layout.PREDICTIONS == 47880
    assert layout.PREDICTIONS * 32 == 1532160
    assert all(len(pin) == 64 for pin in layout.implementation().values())
    for name in ("base", "designer", "../tester/fixed", "tester-league-0", "supervised-2731503"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, name)
    for part in (True, 5, -1):
        with pytest.raises(ValueError):
            layout.logits(tmp_path, "train", part)


def test_published_model(release_snapshot):
    reports = Path("reports")
    if not (reports / "brake-players-replay.json").is_file():
        pytest.skip("Awaiting the brake player release")
    folder = release_snapshot(layout.NAME)
    stamp = layout.adapter(folder, reports)
    example = layout.read(folder / "example.json")
    assert layout.recorded(folder, sha256=stamp["sha256"]) == dict(model=stamp["sha256"], **example)


@pytest.mark.parametrize(
    "args",
    [
        ["--split", "train", "--index", "1920"],
        ["--seed", "1"],
        ["--policy", "base", "--seed", str(p.SEEDS[0])],
        ["--index", "-1"],
        ["--drawing", "X0000000Y0000000"],
        ["--live", "--drawing", "X0Y", "--index", "0"],
        ["--guard-service"],
        ["--live", "--drawing", "YX00000000000000"],
    ],
)
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        cli.main(args)


def test_stored_cli_uses_no_gpu(monkeypatch, capsys):
    import json

    def retrieve(folder, split, i, policy, seed, sha256=None):
        assert split == "repeat" and i == 119 and policy == "league"
        assert seed is None
        return dict(context=119)

    monkeypatch.setattr(layout, "recorded", retrieve)
    cli.main(["--split", "repeat", "--index", "119"])
    assert json.loads(capsys.readouterr().out) == dict(mode="stored", context=119)


def test_fresh_predictions_and_short_group(tmp_path, monkeypatch):
    """Fake only the frozen prefix and predictions. Check groups and storage independently."""
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    from nanollm.workshop import brake_duel as live
    from nanollm.workshop import brake_package as pkg

    rows = json.loads(p.d.PLAN.read_bytes())["drafts"]
    rng = np.random.default_rng(2804)
    values = {k: rng.normal(size=(120, 32)).astype(np.float32) for k in p.names()}
    stored = {k: a.copy() for k, a in values.items()}
    table = c.forecasts(values)
    v = {k: [p.d.ACTIONS[c.winner(x)] for x in series] for k, series in table["designer"].items()}
    q = {k: [c.winner(x) for x in series] for k, series in table["inspector"].items()}
    decisions = dict(votes={"repeat": v}, challenges={"repeat": q}, probabilities={"repeat": table})
    plan = dict(plan=dict(tokenizer="tok"))
    files = {k: (k.split("-")[0], k, k) for k in values if k != "base"}
    monkeypatch.setattr(pkg, "verify", lambda *_: dict(sha256="x"))
    monkeypatch.setattr(layout, "drawings", lambda *_: rows)
    monkeypatch.setattr(
        layout, "read", lambda f: decisions if f.name == "brake-players.json" else plan
    )
    monkeypatch.setattr(layout, "paths", lambda *_: files)
    monkeypatch.setattr(layout, "scores", lambda *_: stored)
    monkeypatch.setattr(
        live.enc.common, "encoder", lambda *_: (SimpleNamespace(revision=p.REVISION), "tok")
    )

    def encode(codec, words, spec, *, exhaustive):
        assert exhaustive
        ids = [rows["repeat"].index(w) if w in rows["repeat"] else 0 for w in words]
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
    for method, seed in [("base", None), ("fixed", p.SEEDS[1]), ("league", None)]:
        for i in (0, 111, 112, 119):
            result = live.predict(tmp_path, tmp_path, split="repeat", i=i, policy=method, seed=seed)
            assert result.pop("contexts") == (16 if i < 112 else 8)
            assert result.pop("id") == api.m.prompt.ident("repeat", i)
            assert result.pop("players") == list(api.required(method, seed))
            assert result.pop("model") == "x"
            assert result == api.choose(
                rows["repeat"][i],
                method,
                seed,
                {k: values[k][i] for k in api.required(method, seed)},
            )
    stored["base"][112, 31] += 1
    with pytest.raises(ValueError, match="Saved and live"):
        live.predict(tmp_path, tmp_path, split="repeat", i=119)

    def unknown(*args):
        raise AssertionError("New requests cannot use a score lookup")

    monkeypatch.setattr(layout, "scores", unknown)
    custom = live.predict(tmp_path, tmp_path, drawing="X00Y002311200000")
    assert custom["contexts"] == 16 and custom["id"] is None
