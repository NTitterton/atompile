"""Enforce the complete policy layout and verify the separate query markers."""

from pathlib import Path

import pytest
import torch

from nanollm.posttrain.encode import save
from nanollm.workshop import pattern_package as pkg

a, api = pkg.a, pkg.api


def test_architecture():
    train = pkg.fit.read(pkg.r.FIT)
    config = pkg.architecture(train, "test")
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
    files = {*pkg.sources(), "architecture.json", "example.json"}
    other = dict(pkg.extras(models, submissions))
    assert other[submissions / "scores.safetensors"] == Path("logits/scores.safetensors")
    assert len(other) == 8
    files.update(map(str, other.values()))
    for seed, role, path in pkg.sh.options():
        name = pkg.weights(Path("."), seed, role)
        assert name.parent == Path(path)
        files.update((str(name), str(name.parent / "adapter_config.json")))
    assert files == pkg.integrity.head_files(pkg.integrity.PATTERN_PLAYERS)


def test_trace(monkeypatch, tmp_path):
    monkeypatch.setattr(pkg.role_io, "check_scores", lambda *a: None)
    z = {k: torch.zeros(api.p.N, api.p.width(k)) for k in api.p.PLAYERS}
    raw = {k: v.tolist() for k, v in z.items()}
    record = dict(payload=a.stamp(raw), picks=api.p.decode(raw, api.p.N)[0])
    (tmp_path / "logits").mkdir()
    save(z, tmp_path / "logits/scores.safetensors")
    assert pkg.payload(tmp_path, {}, record) == raw
    assert pkg.example(record, raw)["decision"]["tester"]["index"] == 0
    for bad in (dict(record, payload="other"), dict(record, picks={})):
        with pytest.raises(ValueError, match="Corrupted"):
            pkg.payload(tmp_path, {}, bad)


def test_copy(tmp_path):
    data = tmp_path / "data"
    data.write_bytes(b"yes")
    redirect = tmp_path / "link"
    redirect.symlink_to(data)
    target = tmp_path / "target"
    for source, dest in [(redirect, target), (target, data), (data, data), (data, redirect)]:
        with pytest.raises(ValueError):
            pkg.copy_one(source, dest)
    pkg.copy_one(data, target)
    assert target.read_bytes() == b"yes"
