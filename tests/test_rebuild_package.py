"""Confirm recovery of both sets of logits, all adapters and a standalone proposal."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest
import torch
from safetensors.torch import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.gears.tournament import fingerprint
from nanollm.workshop import drive_replay
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_fit as p
from nanollm.workshop import rebuild_package as pkg
from nanollm.workshop import rebuild_player as player

SEED = p.seeds()[0]


def synthetic(n=1):
    raw = {"base": torch.tensor([[2.0] + [0.0] * 5 + [5.0, 4.0] + [0.0] * 6] * n)}
    for s, k, _ in pkg.sh.options():
        raw[p.fit.name(s, k)] = torch.tensor(
            [([4.0, 4.0] + [0.0] * 5 + [1.0]) if k == "tester" else [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]
            * n
        )
    values, choices = p.audit.decisions(raw, n)
    return raw, dict(logits=values, choices=choices)


def test_role_specific_decoding():
    _, q = synthetic()
    z = {k: v[0] for k, v in q["logits"].items()}
    actual = player.describe("league", SEED, z)
    assert actual["proposal"] == "B"
    assert actual["tester"]["action"] == 7
    assert actual["tester"]["logits"] == [-1.0] + [0.0] * 6 + [1.0]
    assert actual["tester"]["drive"] == "torque"
    assert actual["tester"]["case"] == "cold_reverse"
    assert player.describe("base", None, z)["proposal"] == "A"
    assert "tester" not in player.describe("supervised", SEED, z)
    assert "tester" not in player.describe("direct", SEED, z)
    for role, seed in (
        ("tester", SEED),
        ("unknown", None),
        ("base", SEED),
        ("league", None),
        ("supervised", False),
    ):
        with pytest.raises(ValueError):
            player.describe(role, seed, z)
    z[p.fit.name(SEED, "tester")][0] = float("inf")
    with pytest.raises(ValueError):
        player.describe("league", SEED, z)


def test_prompt_includes_only_draft():
    _, q = synthetic(2)
    site = r.sites()["opening"][1]
    x = asdict(site)
    obs = [(x, [1] * 8), (x, [1, 0] * 4)]
    source = dict(observed=q, swapped=deepcopy(q))
    one = pkg.example(obs, source)
    assert one["id"] == "screen.0001"
    b, s = drive_replay.request(one["alternative"])
    assert s == site and b == r.menu(site)[2]
    assert player.recorded(obs, source, "base", None)["alternative"] is None
    other = player.recorded(obs, source, "league", SEED, "swapped", 1)
    assert one["feedback"] == [1, 0] * 4 and other["feedback"] == [0, 1] * 4
    assert other["opening"] == one["opening"] and other["prompt"] != one["prompt"]
    source["observed"]["choices"][p.fit.name(SEED, "tester")][1] = 0
    with pytest.raises(ValueError, match="committed"):
        pkg.example(obs, source)


def test_single_prompt_path(monkeypatch):
    raw, _ = synthetic()

    class Fake:
        def __init__(self, net, codec):
            self.role = "base"

        def use(self, weights):
            self.role = weights

        def __call__(self, x, n):
            assert x.shape == (1, 4, 2) and n.tolist() == [3]
            if self.role == "base":
                return raw["base"]
            v = raw[p.fit.name(SEED, self.role)]
            return (
                torch.cat((torch.zeros(1, 6), v), 1)
                if self.role == "tester"
                else torch.cat((v, torch.zeros(1, 8)), 1)
            )

    monkeypatch.setattr(torch.Tensor, "cuda", lambda x: x)
    monkeypatch.setattr(
        player.role_io.cache, "prefill", lambda *a, batch: torch.zeros((batch, 4, 2))
    )
    monkeypatch.setattr(p.prefix, "validate", lambda x, n: None)
    monkeypatch.setattr(player.fit, "Player", Fake)
    inputs = SimpleNamespace(ids=torch.zeros((1, 4)), lengths=torch.tensor([3]))
    seen = []

    def load(s, k):
        assert s == SEED
        seen.append(k)
        return k

    def run(policy, seed):
        return player.query(None, None, inputs, policy, seed, load, lambda force: None)

    assert run("base", None)["proposal"] == "A"
    assert run("league", SEED)["tester"]["action"] == 7
    assert run("direct", SEED)["proposal"] == "B"
    assert seen == ["tester", "league", "direct"]
    inputs.ids = torch.zeros((2, 4))
    with pytest.raises(ValueError, match="one request"):
        run("base", None)


def test_layout():
    keys = set(pkg.sources()) | {"example.json", "drafts.json", "architecture.json"}
    for s, k, sub in pkg.sh.options():
        keys.add((Path(sub) / "adapter_config.json").as_posix())
        keys.add(pkg.weights(Path(), s, k).as_posix())
    for key, _ in pkg.extras():
        keys.add(f"logits/{key}.safetensors")
    assert len(keys) == 47
    assert keys == integrity.head_files(integrity.REBUILD_PLAYERS)
    assert "drafts.json" not in integrity.head_files(integrity.SHIM_PLAYERS)


def test_export_and_read(tmp_path, monkeypatch):
    for mod, attrs in (
        (r, ("TRAIN", "FIT", "OPENING", "CHOICES", "SCREEN", "FINAL", "REPORT")),
        (pkg, ("CARD",)),
        (pkg.archive, ("RECEIPT",)),
    ):
        for key in attrs:
            monkeypatch.setattr(mod, key, tmp_path / getattr(mod, key).name)
    monkeypatch.setitem(r.PREREQUISITES, "test", r.FINAL)
    pkg.CARD.write_text("Artificial tensors for this test")
    for target in (r.TRAIN, r.OPENING, r.SCREEN):
        atomic_json(target, dict(name=target.name))
    src = tmp_path / "run"
    model = src / "models"
    (src / "predict").mkdir(parents=True)
    meta = dict(
        source=p.source(),
        seeds={},
        prefix_plan=dict(final_batch=16),
        prefix=dict(plan=dict(tokens=dict(vocabulary=list(range(14))))),
    )
    gen = torch.Generator().manual_seed(16)
    for seed, role, _ in pkg.sh.options():
        sub = model / str(seed)
        sub.mkdir(exist_ok=True, parents=True)
        raw = {k: torch.rand(v, generator=gen) for k, v in pkg.role_io.peft_io.shapes().items()}
        path = sub / (role + ".safetensors")
        save_file(raw, path)
        meta["seeds"].setdefault(str(seed), {"files": {}})["files"][path.name] = digest(path)
    obs = [(asdict(x), [1, 0] * 4) for x in r.sites()["opening"]]
    raw, decisions = synthetic(len(obs))
    choice = {}
    for name, relative in pkg.extras():
        path = src / relative
        save_file(raw if name in p.MODES else {"fixture": torch.ones(2)}, path)
        if name == "base":
            meta[name] = digest(path)
        elif name in p.MODES:
            choice[name] = dict(**decisions, run=dict(scores=digest(path)))
        else:
            meta["seeds"][relative.parts[1]]["files"][path.name] = digest(path)
    atomic_json(model / "fit.json", meta)
    atomic_json(r.FIT, dict(**pkg.inputs.binding(), run=meta))
    atomic_json(
        r.CHOICES,
        dict(**pkg.inputs.proposed(), observations=fingerprint(obs), source=p.source(), **choice),
    )
    chain = dict(**pkg.inputs.proposed(), choices=digest(r.CHOICES), screen=digest(r.SCREEN))
    atomic_json(r.FINAL, chain)
    seal = digest(r.FINAL)
    manifest = "d" * 64
    atomic_json(pkg.archive.RECEIPT, dict(sha256=manifest, protocol=r.PIN, retention=seal))
    atomic_json(r.REPORT, dict(**chain, retention=seal))

    class Stub:
        def __init__(self, folder, sha256):
            assert sha256 == manifest

        def batches(self, table, split):
            assert (table, split) == ("games", "test")
            rows = [dict(stage="screen", installation=x, feedback=b) for x, b in obs]
            yield from pa.Table.from_pylist(rows).to_batches()

    monkeypatch.setattr(pkg, "Snapshot", Stub)
    out = tmp_path / "export"
    note = pkg.build(src, out, seal, manifest, tmp_path)
    pin = note["model"]["sha256"]
    assert note["model"]["files"] == 48
    assert pkg.verify(out, pin) == note["model"]
    assert pkg.observation_list(out, p.fit.read(r.CHOICES)) == obs
    assert p.fit.read(out / "example.json")["decision"]["tester"]["action"] == 7
    rows = p.fit.read(out / "drafts.json")
    rows[0]["feedback"] = [0] * 8
    atomic_json(out / "drafts.json", rows)
    with pytest.raises(ValueError, match="deployment"):
        pkg.observation_list(out, p.fit.read(r.CHOICES))
    with pytest.raises(ValueError, match="Changed snapshot"):
        pkg.verify(out, pin)


def test_exact_prediction_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay_rebuild

    z, ref = synthetic(5)
    assert replay_rebuild.compare(z, ref, 5) == dict(
        decisions=65, logits=5 * (14 + 3 * (18 + 8)), policies=13
    )
    z["base"][1, 0] += 0.01
    with pytest.raises(ValueError, match="scores"):
        replay_rebuild.compare(z, ref, 5)
