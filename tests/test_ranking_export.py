"""Build all 24 adapter folders with artificial PEFT tensors in a scratch directory."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from atompile import integrity
from atompile.fetch import atomic_json, digest
from nanollm.workshop import ranking_package as pkg

k, c = pkg.k, pkg.c


def test_bundle(tmp_path, monkeypatch):
    for mod, names in (
        (k, ("FIT", "DECISIONS", "MEASURES", "REPORT")),
        (pkg, ("CARD",)),
        (pkg.archive, ("RECEIPT",)),
    ):
        for key in names:
            monkeypatch.setattr(mod, key, tmp_path / getattr(mod, key).name)
    pkg.CARD.write_text("Artificial weights")
    atomic_json(k.MEASURES, dict(test=True))
    rows = k.q.read(k.OFFERS)
    menus = [c.game.observe(q) for q in rows]
    scratch = tmp_path / "example"
    dest = tmp_path / "exported"
    rng = torch.Generator().manual_seed(32245)
    report = dict(
        protocol=k.PIN, menus=pkg.r.MENUS, original=digest(k.a.FIT), source=pkg.r.source(), views={}
    )
    for view in c.rank.VIEWS:
        root = scratch / view
        root.mkdir(parents=True)
        tokens = dict(vocabulary=list(range(14)))
        prompt = dict(
            view=view,
            revision=pkg.sh.shims.settings()["revision"],
            tokens=tokens,
            final_batch=16,
            microbatch=6,
        )
        run = dict(
            seeds={},
            prefix_plan=prompt,
            prefix=dict(plan=prompt),
            protocol=k.PIN,
            training="training",
            menus=pkg.r.MENUS,
            games="g",
            ordered_labels="q",
            source=report["source"],
        )
        base = root / "base.safetensors"
        save_file(dict(base=torch.ones(2)), base)
        run["base"] = digest(base)
        for seed, role, _ in pkg.sh.options():
            folder = root / str(seed)
            folder.mkdir(exist_ok=True)
            path = folder / (role + ".safetensors")
            raw = {k: torch.rand(v, generator=rng) for k, v in pkg.peft_io.shapes().items()}
            save_file(raw, path)
            files = run["seeds"].setdefault(str(seed), dict(files={}))["files"]
            files[path.name] = digest(path)
            for name in ("trace", "scores"):
                f = folder / (name + ".safetensors")
                if not f.exists():
                    save_file(dict(test=torch.ones(1)), f)
                files[f.name] = digest(f)
        report["views"][view] = dict(run=run)
    atomic_json(k.FIT, report)
    assert len(pkg.adapters(report)) == 24
    meta = pkg.architecture(report, "test")
    assert len(set(meta["paths"].values())) == 24
    assert meta["paths"][meta["primary"]] == "."
    assert meta["paths"]["ranked.2731503-league"] == "ranked"
    reserved = set(pkg.sources()) | {"example.json", "architecture.json", "observations.json"}
    for path in meta["paths"].values():
        for file in ("adapter_config.json", "adapter_model.safetensors"):
            reserved.add(str(Path(path) / file))
    payload = {}
    doc = dict(**pkg.p.spec(menus, digest(k.FIT)), runs={}, views={})
    (scratch / "predict").mkdir()
    for view in c.VIEWS:
        tensors = {
            name: torch.rand((len(menus), *pkg.t.dimensions(view, name)), generator=rng)
            for name in c.PLAYERS
        }
        raw = payload[view] = {k: v.tolist() for k, v in tensors.items()}
        path = scratch / "predict" / (view + ".safetensors")
        save_file(tensors, path)
        doc["runs"][view] = dict(scores=digest(path))
        doc["views"][view] = c.describe(view, menus, raw)
    for relative, _, _ in pkg.extras(report, doc):
        reserved.add(str(relative))
    assert len(reserved) == 78 and reserved == integrity.head_files(integrity.RANKING_PLAYERS)
    assert reserved != integrity.head_files(integrity.SECTOR_PLAYERS)
    atomic_json(k.DECISIONS, doc)
    seal = digest(k.DECISIONS)
    atomic_json(
        k.REPORT,
        dict(
            protocol=k.PIN,
            menus=pkg.r.MENUS,
            choices=seal,
            fit=digest(k.FIT),
            test=digest(k.MEASURES),
        ),
    )
    manifest = "5" * 64
    atomic_json(
        pkg.archive.RECEIPT,
        dict(
            protocol=k.PIN,
            menus=pkg.r.MENUS,
            sha256=manifest,
            sources={name: digest(path) for name, path in pkg.archive.sources().items()},
        ),
    )

    def sealed(pin):
        assert pin == seal
        return rows, report, doc, payload

    monkeypatch.setattr(pkg.v, "sealed", sealed)
    monkeypatch.setattr(pkg.t, "evidence", lambda path, sha256: sha256)
    monkeypatch.setattr(
        pkg.t,
        "games",
        lambda db, split: iter(rows) if db == manifest and split == "test" else iter(()),
    )
    record = pkg.build(scratch, dest, seal, manifest, tmp_path)
    pin = record["model"]["sha256"]
    assert record["model"]["files"] == 79 and pkg.verify(dest, pin) == record["model"]
    copy = tmp_path / "recovered"
    pkg.unpack(dest, copy, report, doc, menus)
    for path in scratch.rglob("*.safetensors"):
        assert digest(path) == digest(copy / path.relative_to(scratch))
    assert k.read(copy / "ranked/fit.json") == report["views"]["ranked"]["run"]
    assert k.read(copy / "predict/plan.json") == pkg.p.spec(menus, digest(k.FIT))
    with pytest.raises(ValueError):
        pkg.weights(dest, "original", 2731504, "direct")
    (dest / "ranked/logits/base.safetensors").write_bytes(b"bad")
    with pytest.raises(ValueError):
        pkg.verify(dest, pin)
    with pytest.raises(ValueError):
        pkg.stored(dest, report, doc)
