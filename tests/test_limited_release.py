"""An exported model is only meaningful with the corresponding game and code order."""

from __future__ import annotations

from pathlib import Path

import pytest

from atompile import integrity
from atompile import limited_release as rel

q = rel.q


def test_layout_and_training_traces():
    assert len(set(rel.layout().values())) == 12
    assert rel.layout()[rel.HOME] == "."
    assert len(rel.sources()) == 16
    public = {
        *rel.sources(),
        "architecture.json",
        "codes.json",
        "example.json",
        *[str(Path(p) / "adapter_config.json") for p in rel.layout().values()],
        *[s for _, s in rel.artifacts()],
        *[f"logits/{way}.safetensors" for way in q.WAYS],
    }
    assert public == integrity.head_files(rel.MODEL) and len(public) == 52
    assert rel.dimensions() == dict(questions=96, codes=2508, predictions=6720, logits=471504)
    assert len(set(s for s, _ in rel.artifacts())) == 19
    assert len(set(s for _, s in rel.artifacts())) == 19


def test_unique_factors():
    train = {"run": {"base": "p", "seeds": {}}}
    for branch in ("bounded",):
        train["run"]["seeds"][branch] = {}
        for seed in q.b.SEEDS:
            files = {
                k + ".safetensors": f"{branch}-{seed}-{k}" for k in (*q.t.ARMS, "scores", "trace")
            }
            train["run"]["seeds"][branch][str(seed)] = dict(files=files)
    choices = {"runs": {"first": {"files": {w: w for w in q.WAYS}}}}
    files = rel.assets(train, choices)
    assert files["adapter_model.safetensors"] == "bounded-2731503-league"
    assert files["bounded/direct-2731504/adapter_model.safetensors"] == "bounded-2731504-direct"
    assert files["logits/bounded-2731505-trace.safetensors"] == "bounded-2731505-trace"
    assert len(files) == 21
    files = train["run"]["seeds"]["bounded"]["2731505"]["files"]
    files["league.safetensors"] = files["tester.safetensors"]
    with pytest.raises(ValueError, match="repeated"):
        rel.hashes(train)


def test_receipt():
    if not all(
        p.exists() for p in [*rel.sources().values(), Path("reports/open-exchange-dataset.json")]
    ):
        pytest.skip("Wait for parent data and independent scores")
    files = rel.sources()
    from nanollm.workshop import limited_package as pkg

    prior = rel.read(pkg.archive.RECEIPT)
    pins = rel.common.pins(files)
    train = rel.read(files["training.json"])
    choices = rel.read(files["choices.json"])
    results = rel.read(files["results.json"])
    cfg = pkg.architecture(train, prior["sha256"])
    rel.provenance(cfg, prior, train, choices, results, pins)
    for k in (
        "dictionary.json",
        "menus.json",
        "comparison.json",
        "parent.json",
        "choices.json",
        "training.json",
        "measurements.json",
    ):
        with pytest.raises(ValueError):
            rel.provenance(cfg, prior, train, choices, results, {**pins, k: "e" * 64})
    choices["answers"]["unshared"]["testers"].clear()
    with pytest.raises(ValueError, match="proposal"):
        rel.provenance(cfg, prior, train, choices, results, pins)
