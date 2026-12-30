"""Validate the mapping between optimizer folders, PEFT factors and inference roles."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nanollm.workshop import chain_package as pkg

q = pkg.q


def test_copy_and_restore_closed(tmp_path, monkeypatch):
    models, dest, results, copy = (tmp_path / k for k in ("models", "export", "play", "copy"))
    for place in (models, dest, results, copy):
        place.mkdir()
    for path, _ in pkg.schema.artifacts():
        p = models / path
        p.parent.mkdir(exist_ok=True)
        p.write_text(path)
    for way in q.WAYS:
        (results / (way + ".safetensors")).write_text(way)
    sources = {"README.md": models / "base.safetensors"}
    monkeypatch.setattr(pkg.schema, "sources", lambda: sources)
    pkg.write_outputs(dest, models, results)
    for path in pkg.schema.layout().values():
        assert pkg.read(dest / path / "adapter_config.json") == pkg.io.peft_io.config()
    run = {
        k: "test"
        for k in (
            "version",
            "protocol",
            "inventory",
            "training",
            "tokens",
            "prefix_plan",
            "micro",
            "group",
            "source",
        )
    }
    run["seeds"] = {
        branch: {str(s): dict(seed=s, branch=branch) for s in q.t.SEEDS}
        for branch in q.task.BRANCHES
    }
    pkg.restore(copy, dest, {"run": run})
    for path, name in pkg.schema.artifacts():
        assert (
            (copy / path).read_bytes() == (dest / name).read_bytes() == (models / path).read_bytes()
        )
    assert pkg.read(copy / "fit.json") == run
    assert "seeds" not in pkg.read(copy / "plan.json")
    with pytest.raises(ValueError):
        pkg.write_outputs(dest, models, results)


def test_loading_requires_exact_name(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pkg.r.previous, "reload_weights", lambda who, path: calls.append(path))
    f = pkg.loader(tmp_path)
    with pytest.raises(ValueError):
        f(None, "bad", "league", q.t.SEEDS[0])
    for k, v in pkg.q.ROLES.items():
        f(None, *v)
        assert calls[-1] == tmp_path / pkg.schema.layout()[k] / "adapter_model.safetensors"


def test_architecture():
    token = pkg.read(pkg.enc.TOKENS)["train"]
    cfg = pkg.architecture({"run": {"prefix_plan": token}}, "e" * 64)
    assert cfg["words"] == list("ABCDEF01234567")
    assert cfg["parameters"] == 331776 and len(cfg["paths"]) == 24
    assert cfg["header"] + cfg["tail"] == 136
    assert cfg["default"] == pkg.lookup.DEFAULT == pkg.schema.HOME


def test_data_reader_keeps_matrices(monkeypatch):
    rows = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    values = [[2], [1]]

    def measured(tables, split):
        assert split == "train"
        return [(rows[0], {}, values[0]), (rows[1], {}, None), (rows[2], {}, values[1])]

    def prepare(ck, part, groups):
        assert groups == {"train": [(None, rows[0]), (None, rows[2])]}
        return None, None, SimpleNamespace(plan={"header": "p"})

    monkeypatch.setattr(pkg.db, "measured", measured)
    monkeypatch.setattr(pkg.db, "inventory", lambda x: x)
    monkeypatch.setattr(pkg.enc, "prepare", prepare)
    monkeypatch.setattr(pkg.r, "source", lambda: 42)
    expected = dict(
        version="single-fit-1",
        protocol=pkg.task.RULES,
        inventory="x",
        training="y",
        tokens="z",
        prefix_plan={"header": "p"},
        micro=4,
        group=384,
        source=42,
    )
    train = dict(inventory="x", training="y", tokens="z", run=expected)
    _, _, got, output, gains = pkg.inputs(None, train, None)
    assert output == [rows[0], rows[2]] and gains == values and expected == got
    with pytest.raises(ValueError):
        pkg.inputs(None, dict(train, tokens="w"), None)
