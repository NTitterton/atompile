"""Compare the published trajectories and player scores before exporting any weights."""

from pathlib import Path

import pytest
import torch

from atompile.fetch import atomic_json
from nanollm.posttrain.encode import save
from nanollm.workshop import centered_package as pkg


def test_architecture():
    train = pkg.fit.read(pkg.r.FIT)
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
    other = dict(pkg.extras(models, [submissions / k for k in pkg.layout.CASES]))
    for mode in pkg.layout.CASES:
        assert other[submissions / mode / "scores.safetensors"] == Path("logits") / (
            mode + ".safetensors"
        )
    assert len(other) == 10
    files.update(map(str, other.values()))
    for seed, role, path in pkg.sh.options():
        name = pkg.weights(Path("."), seed, role)
        assert name.parent == Path(path)
        files.update((str(name), str(name.parent / "adapter_config.json")))
    assert files == pkg.integrity.head_files(pkg.integrity.CENTERED_PLAYERS)


def test_raw_and_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg.role_io, "check_scores", lambda *args: None)
    p = pkg.p
    f = pkg.fit
    n = pkg.api
    notes = {k: f.read(n.x.nominal(j, True)) for j, k in n.ROUND.items()}
    prior = f.read(pkg.sources()["prior.json"])
    weights = prior["weights"]["neighbors"]
    seen = {row["word"]: row["passed"] for row in pkg.archive.screens()}
    (tmp_path / "logits").mkdir()
    bank = {}
    atomic_json(tmp_path / "prior.json", prior)
    for j, key in n.ROUND.items():
        note = notes[key]
        bank[key] = [pkg.ui.question(w, seen[w]) for w in note["words"]]
        values = p.s.raw(n.x.nominal(j, True, True), p.t.SCORES)
        save(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in values.items()},
            tmp_path / "logits" / (key + ".safetensors"),
        )
    raw = pkg.payload(tmp_path, f.read(pkg.r.FIT), notes, bank)
    example = pkg.example(bank, notes, raw, weights)
    assert example["decision"]["choice"] == 32 and example["decision"]["unrestricted"] == 31
    known = {}
    for key, note in notes.items():
        for i, word in enumerate(note["words"]):
            known[word] = (
                bank[key][i],
                pkg.ui.select({k: v[i] for k, v in raw[key].items()}, "ensemble", None),
            )
        for planned in note["choices"]["league"]:
            req, logits = known[planned["parent"]]
            submit = pkg.ui.describe(
                req, "ensemble", None, logits, weights, eligible=planned["eligible"]
            )["decision"]
            assert submit["choice"] == planned["action"] and submit["word"] == planned["target"]
    assert len(known) == 391
    bank["third"][0], bank["third"][1] = bank["third"][1], bank["third"][0]
    with pytest.raises(ValueError):
        pkg.payload(tmp_path, f.read(pkg.r.FIT), notes, bank)
