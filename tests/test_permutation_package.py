"""Keep all projection directories separate and check stored and live decisions."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import integrity
from atompile import permutation_release as layout
from scripts.workshop import try_shuffled_players as cli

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
    assert integrity.head_files(integrity.SHUFFLED_PLAYERS) == names
    assert len(names) == 91 and layout.PREDICTIONS == 53280
    for bad in ("designer-fixed-27010171", "inspector-league-27010171", "../unknown"):
        with pytest.raises(ValueError):
            layout.weights(tmp_path, bad)
    with pytest.raises(ValueError):
        layout.logits(tmp_path, 6)


@pytest.mark.parametrize(
    "args",
    [
        ["--view", "missing"],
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
    def retrieve(folder, i, policy, seed, *, role, view, sha256=None):
        assert i == 479 and policy == "mixed-league" and seed is None
        assert role == "inspector" and view == "mirrored"
        return dict(id=i)

    monkeypatch.setattr(layout, "recorded", retrieve)
    cli.main(["--index", "479", "--view", "mirrored", "--role", "inspector"])
    assert json.loads(capsys.readouterr().out) == dict(mode="stored", id=479)


def test_inference_uses_the_right_batch(monkeypatch, tmp_path):
    import torch

    from atompile import shuffled_cuts as r
    from nanollm.workshop import permutation_duel as live
    from nanollm.workshop import permutation_package as pkg

    choices = {v: {role: {k: [0] * 480 for k in c.TEAMS} for role in p.ROLES} for v in r.VIEWS}
    rng = np.random.default_rng(176)
    values = {k: rng.standard_normal((240, 32), dtype=np.float32) for k in c.PLAYERS}
    q = "X00Y002311200000"
    code = api.choose(
        q,
        "mixed-fixed",
        None,
        {k: values[k][-1] for k in api.required("mixed-fixed", None, "inspector")},
        "inspector",
        i=479,
        view="mirrored",
    )
    choices["mirrored"]["inspector"]["mixed-fixed"][479] = code["physical"]
    monkeypatch.setattr(pkg, "verify", lambda *_: dict(sha256="x"))
    monkeypatch.setattr(layout, "snapshots", lambda *_: ({"plan": {"tokenizer": "tok"}}, {}))
    monkeypatch.setattr(layout, "paths", lambda *_: {})
    monkeypatch.setattr(layout, "read", lambda *_: dict(choices=choices))
    monkeypatch.setattr(layout, "scores", lambda f, j: values if j == 5 else {})
    monkeypatch.setattr(
        live.enc.common, "encoder", lambda *_: (SimpleNamespace(revision=p.REVISION), "tok")
    )
    monkeypatch.setattr(live.run.blocks, "Guard", lambda **kw: nullcontext(lambda **kw: None))
    monkeypatch.setattr(live.run.blocks, "Weights", lambda *_: None)
    monkeypatch.setattr(live.run.backbone, "checkpoint", lambda *_: None)
    monkeypatch.setattr(torch, "manual_seed", lambda *_: None)
    monkeypatch.setattr(live.run, "Player", lambda *_: None)
    monkeypatch.setattr(live, "pack", lambda f, codec, drawing, i, view: ([q] * 16, 15, None))

    def forward(net, player, names, files, check, tokens):
        return {k: values[k][-16:].copy() for k in names}

    monkeypatch.setattr(live.previous, "forward", forward)
    y = live.predict(
        tmp_path, tmp_path, i=479, policy="mixed-fixed", role="inspector", view="mirrored"
    )
    assert y["filed"] and y["id"] == "perm-test-0479"
    assert all(y[k] == v for k, v in code.items())

    def change(*args):
        out = forward(*args)
        out["base"][0, 0] += 1
        return out

    monkeypatch.setattr(live.previous, "forward", change)
    with pytest.raises(ValueError, match="Saved and live"):
        live.predict(
            tmp_path, tmp_path, i=479, policy="mixed-fixed", role="inspector", view="mirrored"
        )


def test_known_model():
    from nanollm.workshop import permutation_package as pkg

    if not pkg.AUDIT.exists():
        pytest.skip("Pending model release")
    exported = layout.read(pkg.EXPORT)
    audit = layout.read(pkg.AUDIT)
    assert set(exported["adapters"]) == set(audit["operators"]) == set(api.KEYS)
    assert len(set(exported["adapters"].values())) == 36
    assert audit["recovery"]["logits"] == 1704960
    assert audit["model"] == exported["model"]
