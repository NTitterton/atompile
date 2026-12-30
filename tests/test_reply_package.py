"""Require both supplied prompts, versioned controls and full optimization traces."""

import importlib
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("torch")
m = importlib.import_module("nanollm.workshop.reply_package")


def test_variants():
    layout = {}
    for mode, seed, role, key, sub in m.guide.variants():
        path = m.weights(Path("views"), mode, seed, role)
        assert path.parent == Path("views") / sub
        layout[key] = path
    assert len(set(layout.values())) == 12
    assert layout["informed/reply-2731503"] == Path("views/adapter_model.safetensors")
    with pytest.raises(ValueError):
        m.weights(Path("views"), "informed", m.moves.SEEDS[1], "tester")


def test_architecture(monkeypatch):
    anchors = dict(plain="a" * 64, informed="b" * 64)
    monkeypatch.setattr(m.guide, "parents", lambda _: anchors)
    info = m.architecture("c" * 64)
    assert info["controls"] == anchors
    assert info["protocol"] == m.model.SPEC
    assert info["views"] == dict(plain="plain", informed="informed")
    assert info["width"] == 400
    assert set(info["paths"]) == set(m.moves.DESIGNERS)
    assert "tester" not in info
    assert set(info["objectives"]) == set(m.moves.ROLES)


def test_mismatched_views(tmp_path):
    (tmp_path / "logits").mkdir()
    file = tmp_path / "logits" / "plain.safetensors"
    file.write_bytes(b"not-a-tensor")
    runs = {"plain": [dict(scores=m.digest(file)), dict(scores="wrong")]}
    with pytest.raises(ValueError, match="Different test runs"):
        m.values(tmp_path, dict(runs=runs))


def test_audit():
    if not m.AUDIT.is_file():
        pytest.skip("Awaiting released checkpoints")
    info = m.fit.read(m.AUDIT)
    receipt = m.fit.read(m.EXPORT)
    assert all(info[k] == receipt[k] == v for k, v in m.guide.study(m.REPORTS).items())
    assert len(info["operators"]["operators"]) == 12
    assert receipt["adapters"] == m.guide.hashes(m.fit.read(m.model.REPORT))
    assert info["recovery"]["logits"] == 8309760
    assert info["recovery"]["predictions"] == 11520
