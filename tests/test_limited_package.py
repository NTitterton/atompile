"""Validate the mapping between optimizer folders, PEFT factors and inference roles."""

from __future__ import annotations

import pytest

from nanollm.workshop import limited_package as pkg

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
            "original",
        )
    }
    run["seeds"] = {
        branch: {str(s): dict(seed=s, branch=branch) for s in q.b.SEEDS} for branch in ("bounded",)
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
        f(None, "bad", "league", q.b.SEEDS[0])
    for k, v in pkg.lookup.ROLES.items():
        f(None, *v)
        assert calls[-1] == tmp_path / pkg.schema.layout()[k] / "adapter_model.safetensors"


def test_architecture(tmp_path, monkeypatch):
    comparison = tmp_path / "comparison.json"
    comparison.write_text("test")
    monkeypatch.setattr(pkg.schema, "sources", lambda: {"comparison.json": comparison})
    token = pkg.read(pkg.enc.TOKENS)["train"]
    cfg = pkg.architecture({"run": {"prefix_plan": token}}, "e" * 64)
    assert cfg["words"] == list("ABCDEF01234567")
    assert cfg["parameters"] == 331776 and len(cfg["paths"]) == 12
    assert cfg["header"] + cfg["tail"] == 136
    assert cfg["default"] == pkg.lookup.DEFAULT == pkg.schema.HOME


def test_reuse_only_the_original_inputs(monkeypatch):
    base = dict(source="original", training="abc", tokens="tokens")
    train = dict(
        source=pkg.p.b.source(),
        training="abc",
        tokens="tokens",
        protocol=pkg.task.RULES,
        version="bounded-fit-1",
        original=pkg.digest(pkg.r.FIT),
    )
    monkeypatch.setattr(pkg.p.b, "reference", lambda: {"run": base})

    def inputs(tables, training, ck):
        assert training["run"] == base and tables == "tables" and ck == "checkpoint"
        return None, "batch", base, ["example"], [[1]]

    monkeypatch.setattr(pkg.chain, "inputs", inputs)
    assert pkg.inputs("tables", dict(run=train), "checkpoint") == (
        None,
        "batch",
        train,
        ["example"],
        [[1]],
    )
    with pytest.raises(ValueError):
        pkg.inputs("tables", dict(run={**train, "training": "changed"}), "checkpoint")


def test_independent_implementation_is_primary():
    assert pkg.lookup.DEFAULT == "bounded-league-2731503"
    assert pkg.task.SCALE == 4 and pkg.task.AMP == 0.25
