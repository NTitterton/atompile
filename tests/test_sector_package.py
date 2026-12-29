"""In-memory predictions and artificial PEFT factors. No evaluation reactions."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.workshop import sector_fit as p
from nanollm.workshop import sector_package as pkg
from nanollm.workshop import sector_player as player

SEED = p.seeds()[0]
a = p.data
g = p.game


def synthetic(n=1):
    raw = {"base": torch.tensor([[2.0] + [0.0] * 5 + [5.0, 4.0] + [0.0] * 6] * n)}
    for s, k, _ in pkg.sh.options():
        raw[p.fit.name(s, k)] = torch.tensor(
            [([4.0, 4.0] + [0.0] * 5 + [1.0]) if k == "tester" else [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
            * n
        )
    values, choices = p.audit.decisions(raw, n)
    return raw, dict(logits=values, choices=choices)


def test_sector_actions():
    _, ref = synthetic()
    z = {k: v[0] for k, v in ref["logits"].items()}
    d = player.describe("league", SEED, z)
    assert d["letter"] == d["physical"] == "B"
    t = d["tester"]
    assert t["sector"] == 7 and (t["start_degree"], t["stop_degree"]) == (315, 360)
    assert t["logits"] == [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert player.describe("league", SEED, z, "relabelled") == dict(d, physical="E")
    assert player.describe("base", None, z)["letter"] == "A"
    for role in ("supervised", "direct"):
        assert "tester" not in player.describe(role, SEED, z)
    for role, seed in (
        ("base", SEED),
        ("tester", SEED),
        ("unknown", None),
        ("league", None),
        ("direct", True),
    ):
        with pytest.raises(ValueError):
            player.describe(role, seed, z)
    for bad in ([0.1] * 8, [1.0] * 7, [float("inf")] * 8):
        z[p.fit.name(SEED, "tester")] = bad
        with pytest.raises(ValueError):
            player.describe("league", SEED, z)


def test_single_request(monkeypatch):
    _, ref = synthetic()
    z = {k: v[0] for k, v in ref["logits"].items()}
    called = []

    def scores(net, codec, tokens, name, policy, seed, weights, check):
        called.append((name, policy, seed))
        return z

    monkeypatch.setattr(pkg.io, "scores", scores)
    assert (
        player.query(None, None, None, "league", SEED, None, None, "relabelled")["physical"] == "E"
    )
    assert called == [(f"{SEED}-league", "league", SEED)]


def test_recorded():
    obs = p.enc.training()[:2]
    _, ref = synthetic(2)
    source = {mode: deepcopy(ref) for mode in g.MODES}
    ex = pkg.example(obs, source)
    assert ex["observation"] == obs[0]
    assert ex["prompt"] == g.prompt(obs[0]) and set(obs[0]) == {"mass_Da", "score_milli", "options"}
    r = player.recorded(obs, source, "league", SEED, "relabelled", 1)
    assert r["decision"]["physical"] == "E"
    assert r["prompt"] == g.prompt(obs[1], "relabelled")
    with pytest.raises(ValueError, match="drawing"):
        player.recorded(obs, source, "base", None, i=-1)
    source["ordered"]["choices"][p.fit.name(SEED, "tester")][0] = 0
    with pytest.raises(ValueError, match="recorded"):
        pkg.example(obs, source)


def test_layout():
    keys = set(pkg.sources()) | {"example.json", "architecture.json", "observations.json"}
    for s, k, sub in pkg.sh.options():
        keys.add((Path(sub) / "adapter_config.json").as_posix())
        keys.add(pkg.io.weights(Path(), s, k).as_posix())
    for key, _ in pkg.io.extras(g.MODES):
        keys.add(f"logits/{key}.safetensors")
    assert len(keys) == 46 and keys == integrity.head_files(integrity.SECTOR_PLAYERS)
    assert "observations.json" not in integrity.head_files(integrity.REBUILD_PLAYERS)


def test_export_and_read(tmp_path, monkeypatch):
    for mod, names in (
        (a, ("TRAIN", "FIT", "CHOICES", "TEST", "REPORT")),
        (pkg, ("CARD",)),
        (pkg.archive, ("RECEIPT",)),
    ):
        for name in names:
            monkeypatch.setattr(mod, name, tmp_path / getattr(mod, name).name)
    pkg.CARD.write_text("Testing the sector package with artificial tensors")
    atomic_json(a.TRAIN, dict(mock=True))
    atomic_json(a.TEST, dict(mock=True))
    src = tmp_path / "source"
    model = src / "models"
    (src / "predict").mkdir(parents=True)
    meta = dict(
        source=p.source(),
        seeds={},
        prefix_plan=dict(final_batch=16),
        prefix=dict(plan=dict(tokens=dict(vocabulary=list(range(14))))),
    )
    rng = torch.Generator().manual_seed(141)
    for seed, role, _ in pkg.sh.options():
        sub = model / str(seed)
        sub.mkdir(exist_ok=True, parents=True)
        fake = {k: torch.rand(v, generator=rng) for k, v in pkg.io.peft_io.shapes().items()}
        path = sub / (role + ".safetensors")
        save_file(fake, path)
        meta["seeds"].setdefault(str(seed), {"files": {}})["files"][path.name] = digest(path)
    rows = a.menus("test")
    obs = [g.observe(r) for r in rows]
    raw, ref = synthetic(len(obs))
    decisions = {}
    for name, relative in pkg.io.extras(g.MODES):
        path = src / relative
        save_file(raw if name in g.MODES else {"fixture": torch.ones(2)}, path)
        if name == "base":
            meta[name] = digest(path)
        elif name in g.MODES:
            decisions[name] = dict(**ref, run=dict(scores=digest(path)))
        else:
            meta["seeds"][relative.parts[1]]["files"][path.name] = digest(path)
    atomic_json(model / "fit.json", meta)
    atomic_json(a.FIT, dict(**p.binding(), run=meta))
    controls = {k: [0] * len(obs) for k in pkg.table.sector_results.RULES}
    atomic_json(a.CHOICES, dict(**p.request(obs), controls=controls, **decisions))
    seal = digest(a.CHOICES)
    manifest = "a" * 64
    atomic_json(a.REPORT, dict(**p.binding(), fit=digest(a.FIT), choices=seal, test=digest(a.TEST)))
    atomic_json(
        pkg.archive.RECEIPT,
        dict(
            sha256=manifest,
            protocol=a.CONFIG,
            menus=a.MENUS,
            sources={k: digest(v) for k, v in pkg.archive.sources().items()},
        ),
    )
    monkeypatch.setattr(pkg.table, "evidence", lambda data, sha256: sha256)

    def games(db, split):
        assert db == manifest and split == "test"
        return iter(rows)

    monkeypatch.setattr(pkg.table, "games", games)
    dest = tmp_path / "model"
    note = pkg.build(src, dest, seal, manifest, tmp_path)
    pin = note["model"]["sha256"]
    assert note["model"]["files"] == 47
    assert pkg.verify(dest, pin) == note["model"]
    assert pkg.observation_list(dest, p.fit.read(a.CHOICES)) == obs
    assert p.fit.read(dest / "example.json")["decision"]["tester"]["sector"] == 7
    pkg.io.unpack(dest, tmp_path / "copy", p.fit.read(a.FIT), p.fit.read(a.CHOICES), g.MODES)
    for _, relative in pkg.io.extras(g.MODES):
        assert digest(tmp_path / "copy" / relative) == digest(src / relative)
    obs[0]["mass_Da"] -= 1
    atomic_json(dest / "observations.json", obs)
    with pytest.raises(ValueError, match="observations"):
        pkg.observation_list(dest, p.fit.read(a.CHOICES))
    with pytest.raises(ValueError, match="Changed snapshot"):
        pkg.verify(dest, pin)


def test_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay_sectors

    raw, ref = synthetic(3)
    assert replay_sectors.compare(raw, ref, 3) == dict(decisions=39, logits=276, policies=13)
    raw["base"][2, 0] += 0.01
    with pytest.raises(ValueError, match="scores"):
        replay_sectors.compare(raw, ref, 3)
