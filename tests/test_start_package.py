"""Check the 12 adapter paths and test feedback before updating the release index."""

from pathlib import Path

import numpy as np
import pytest
import torch

from nanollm.posttrain.encode import save
from nanollm.workshop import start_package as pkg


def test_architecture():
    train = pkg.fit.read(pkg.r.FIT if pkg.r.FIT.is_file() else pkg.common.r.FIT)
    config = pkg.architecture(train, "test")
    assert config["protocol"] == pkg.io.PIN
    assert len(config["markers"]) == 17
    assert config["markers"][-1] == " T="
    assert config["tokens"] == train["run"]["prefix_plan"]["tokens"]["vocabulary"]
    assert config["prefix_batch"] == 4 and config["final_batch"] == 16
    assert config["paths"]["2731503-league"] == "."
    assert len(set(pkg.sh.adapter_hashes(train).values())) == 12
    assert len(config["query_offsets"]) == 17


def test_layout():
    models = Path("models")
    submissions = Path("choices")
    files = {*pkg.sources(), "architecture.json", "example.json", "questions.json"}
    other = dict(pkg.extras(models, submissions))
    assert other[submissions / "scores.safetensors"] == Path("logits/scores.safetensors")
    assert len(other) == 8
    files.update(map(str, other.values()))
    for seed, role, path in pkg.sh.options():
        name = pkg.weights(Path("."), seed, role)
        assert name.parent == Path(path)
        files.update((str(name), str(name.parent / "adapter_config.json")))
    assert files == pkg.integrity.head_files(pkg.integrity.START_PLAYERS)


def test_submission(tmp_path, monkeypatch):
    monkeypatch.setattr(pkg.role_io, "check_scores", lambda *args: None)
    c = pkg.c
    panel = pkg.fit.read(pkg.io.PLAN)
    train = dict(
        table=pkg.g.prior(panel["train"], np.zeros((512, 48, 8), dtype=np.int64)),
        plan=pkg.digest(pkg.io.PLAN),
        rules=pkg.io.PIN,
    )
    bank = [pkg.ui.question(w, "0" * 32) for w in c.batch(panel)]
    train["prompts"] = {
        k: pkg.g.stamp([pkg.ui.question(w, "0" * 32)["prompt"] for w in panel[k]])
        for k in ("test", "example")
    }
    pkg.validate(bank, panel, train)
    data = {k: torch.zeros(144, c.raw.width(k)) for k in c.PLAYERS}
    raw = {k: v.tolist() for k, v in data.items()}
    picks, _ = c.propose(panel, train, raw)
    doc = dict(
        version="launch-picks-1",
        runs=[{}, {}],
        questions=144,
        picks=picks,
        payload=pkg.g.stamp(raw),
        plan=train["plan"],
        rules=train["rules"],
    )
    path = tmp_path / "logits"
    path.mkdir()
    save(data, path / "scores.safetensors")
    assert pkg.payload(tmp_path, {}, doc, panel, train) == raw
    q = pkg.example(bank, doc, raw)
    assert q["prompt"] == q["request"]["prompt"]
    assert q["decision"]["tester"]["choice"] == 0
    doc["picks"]["moves"]["league-2731503"][0] = 1
    with pytest.raises(ValueError):
        pkg.example(bank, doc, raw)
    with pytest.raises(ValueError):
        pkg.payload(tmp_path, {}, doc, panel, train)
    with pytest.raises(ValueError):
        pkg.validate(bank[::-1], panel, train)
    bank[-1] = pkg.ui.question(bank[-1]["draft"], "f" * 32)
    with pytest.raises(ValueError):
        pkg.validate(bank, panel, train)
