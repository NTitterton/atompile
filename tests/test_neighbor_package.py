"""Check both validation cases and committed signals, including the initial test of one designer."""

from pathlib import Path

import pytest
import torch

from atompile.fetch import atomic_json
from nanollm.posttrain.encode import save
from nanollm.workshop import neighbor_package as pkg


def test_architecture():
    train = pkg.fit.read(pkg.r.FIT if pkg.r.FIT.is_file() else pkg.r.original.FIT)
    config = pkg.architecture(train, "test")
    assert config["protocol"] == pkg.io.PIN
    assert len(config["markers"]) == 17
    assert config["tokens"] == train["run"]["prefix_plan"]["tokens"]["vocabulary"]
    assert config["coefficient_scale"] == 100_000_000
    assert config["prefix_batch"] == 4 and config["final_batch"] == 16
    assert config["paths"]["2731503-league"] == "."
    assert len(set(pkg.sh.adapter_hashes(train).values())) == 12
    assert len(config["query_offsets"]) == 17


def test_layout():
    models = Path("models")
    submissions = Path("choices")
    files = {*pkg.sources(), "architecture.json", "example.json", "questions.json"}
    other = dict(pkg.extras(models, submissions))
    for mode in pkg.c.CASES:
        assert other[submissions / mode / "scores.safetensors"] == Path("logits") / (
            mode + ".safetensors"
        )
    assert len(other) == 9
    files.update(map(str, other.values()))
    for seed, role, path in pkg.sh.options():
        name = pkg.weights(Path("."), seed, role)
        assert name.parent == Path(path)
        files.update((str(name), str(name.parent / "adapter_config.json")))
    assert files == pkg.integrity.head_files(pkg.integrity.NEIGHBOR_PLAYERS)


def test_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg.role_io, "check_scores", lambda *args: None)
    c = pkg.c
    words = pkg.fit.read(pkg.io.OLD)["train"]
    table = pkg.fit.read(pkg.io.TRAINING)["table"]
    panel = dict(drafts=words)
    bank = [pkg.ui.question(w, f"{i:032x}") for i, w in enumerate(words)]
    initial = dict(prompts={})
    for case in c.CASES:
        text = [
            pkg.ui.question(w, bank[(i + int(case == "swapped")) % 512]["passed"])["prompt"]
            for i, w in enumerate(words)
        ]
        initial["prompts"][case] = pkg.g.stamp(text)
    pkg.validate(bank, panel, initial)
    weights = {
        k: [0] * pkg.io.model.design([words[0]], offsets).shape[1]
        for k, offsets in pkg.io.OFFSETS.items()
    }
    prior = dict(weights=weights, rules=pkg.io.PIN, coefficient_scale=pkg.io.model.SCALE)
    data = {k: torch.zeros(512, c.old.raw.width(k.partition("-")[2] or k)) for k in c.RAW}
    raw = {mode: {k: v.tolist() for k, v in data.items()} for mode in c.CASES}
    picks, _ = c.propose(words, prior, table, raw)
    note = dict(
        runs={mode: [{}, {}] for mode in c.CASES},
        words=pkg.g.stamp(words),
        questions=512,
        picks=picks,
        payload=pkg.g.stamp(raw),
        rules=pkg.io.PIN,
    )
    path = tmp_path / "logits"
    path.mkdir()
    for mode in c.CASES:
        save(data, path / (mode + ".safetensors"))
    for label, doc in (("inputs", panel), ("prior", prior), ("previous", dict(table=table))):
        atomic_json(tmp_path / (label + ".json"), doc)
    assert pkg.payload(tmp_path, {}, note) == raw
    assert pkg.example(bank, note, raw, weights["neighbors"])["decision"]["tester"]["choice"] == 0
    picks["cases"]["observed"]["actions"]["corrected-league-2731503"][0] = 1
    with pytest.raises(ValueError):
        pkg.example(bank, note, raw, weights["neighbors"])
    with pytest.raises(ValueError):
        pkg.payload(tmp_path, {}, note)
    with pytest.raises(ValueError):
        pkg.validate(bank[::-1], panel, initial)
    bank[-1] = pkg.ui.question(bank[-1]["draft"], "f" * 32)
    with pytest.raises(ValueError):
        pkg.validate(bank, panel, initial)
