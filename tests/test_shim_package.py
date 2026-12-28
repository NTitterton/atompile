"""Prove PEFT file layout and replay semantics without downloading a model."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.workshop import drive_replay, shims
from nanollm.workshop import shim_package as pkg
from nanollm.workshop import shim_player as player

SEEDS = shims.settings()["fit"]["seeds"]


def fake():
    return dict(
        base=[2.0] + [0.0] * 5 + [5.0, 4.0] + [0.0] * 6,
        designer=[0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        tester=[4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )


def test_decision_saves_exact_site(tmp_path):
    first = fake()
    other = deepcopy(first)
    other["designer"][3] = 2.0
    site = shims.sites()["train"][10]
    out = player.decision(site, SEEDS[0], "league", first, other)
    assert out["primary"]["mounting"] == "B"
    assert out["alternate"]["mounting"] == "D"
    assert out["primary"]["tester"] == "7" and out["primary"]["expected_case"] == "cold_reverse"
    folder = tmp_path / "demo"
    player.save(folder, out, dict(kind="test"))
    b, s = drive_replay.request(json.loads((folder / "request.json").read_bytes()))
    assert s == site and b == shims.choices(site)[1]
    with pytest.raises(FileExistsError):
        player.save(folder, out, {})
    assert player.describe(site, SEEDS[1], "base", first)["mounting"] == "A"


@pytest.mark.parametrize(
    "role,seed,values",
    [
        ("wrong", SEEDS[0], fake()),
        ("league", 4, fake()),
        ("supervised", SEEDS[1], dict(fake(), tester=[float("nan")] * 8)),
        ("base", SEEDS[2], dict(fake(), base=[0.0] * 6)),
    ],
)
def test_unguarded_player_input(role, seed, values):
    with pytest.raises(ValueError):
        player.describe(None, seed, role, values)


def test_layout():
    expected = integrity.head_files(integrity.SHIM_PLAYERS)
    paths = pkg.layout()
    assert len(paths) == len(set(paths.values())) == 12
    assert paths[f"{SEEDS[0]}-league"] == "."
    assert len(expected) == 42
    keys = set(pkg.sources()) | {"architecture.json", "example.json"}
    for s, k, sub in pkg.options():
        keys.add((Path(sub) / "adapter_config.json").as_posix())
        keys.add(pkg.weights(Path(), s, k).as_posix())
    for key, _ in pkg.extras():
        keys.add(f"logits/{key}.safetensors")
    assert keys == set(expected)
    with pytest.raises(ValueError):
        pkg.weights(Path(), 0, "league")


def test_export_roundtrip_with_artificial_factors(tmp_path, monkeypatch):
    for mod, attrs in [
        (shims, ["TRAIN", "SEAL", "REPORT"]),
        (pkg, ["CARD"]),
        (pkg.archive, ["RECEIPT"]),
        (pkg.prefix, ["POLICY"]),
    ]:
        for key in attrs:
            monkeypatch.setattr(mod, key, tmp_path / getattr(mod, key).name)
    pkg.CARD.write_text("Fixture only")
    atomic_json(shims.TRAIN, {"stub": True})
    src = tmp_path / "run"
    model = src / "models"
    pred = src / "predict"
    pred.mkdir(parents=True)
    run = dict(
        source=pkg.fit.source(),
        training=digest(shims.TRAIN),
        seeds={},
        prefix=dict(plan=dict(tokens=dict(vocabulary=list(range(14))))),
    )
    gen = torch.Generator().manual_seed(11)
    for seed, role, _ in pkg.options():
        folder = model / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        state = {k: torch.rand(v, generator=gen) for k, v in pkg.peft_io.shapes().items()}
        p = folder / (role + ".safetensors")
        save_file(state, p)
        run["seeds"].setdefault(str(seed), {"files": {}})["files"][p.name] = digest(p)
    manifest = "d" * 64
    scores = {}
    for key, relative in pkg.extras():
        dest = src / relative
        save_file({"fixture": torch.ones(2)}, dest)
        if key == "base":
            run[key] = digest(dest)
        elif relative.parts[0] == "predict":
            scores[key] = digest(dest)
        else:
            run["seeds"][relative.parts[1]]["files"][relative.name] = digest(dest)
    table = shims.schedule("test")
    atomic_json(model / "fit.json", run)
    atomic_json(
        pkg.prefix.POLICY,
        dict(training=run["training"], run=run, audit=digest(Path(pkg.audit.__file__))),
    )
    choices = dict(
        run=dict(**scores, fit=digest(pkg.prefix.POLICY)),
        protocol=shims.PIN,
        training=run["training"],
        schedule=table,
    )
    z = fake()
    d, t = f"{SEEDS[0]}-league", f"{SEEDS[0]}-tester"
    example = dict(
        logits={"base": [z["base"]], d: [z["designer"]], t: [z["tester"]]}, choices={d: [1], t: [7]}
    )
    choices.update(scores=example, alternate=example)
    atomic_json(shims.SEAL, choices)
    pin = digest(shims.SEAL)
    atomic_json(pkg.archive.RECEIPT, dict(sha256=manifest, choices=pin))
    atomic_json(shims.REPORT, dict(choices=pin))
    stage = tmp_path / "export"
    record = pkg.build(src, stage, pin, manifest)
    assert record["model"]["files"] == 43
    assert record["model"] == pkg.verify(stage, record["model"]["sha256"])
    file = stage / "tester/adapter_model.safetensors"
    file.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        pkg.verify(stage, record["model"]["sha256"])
