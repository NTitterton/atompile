"""Reproduce a coordinate fit using only controlled, unlabeled evaluation requests."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta

pytest.importorskip("torch")


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import fit_coordinates as fit

    return fit


def test_two_training_sources_are_distinct(module):
    v1 = SimpleNamespace(sha256=module.MACHINES)
    assert digest(module.export.fit.checks.CONFIG) == module.CONFIG
    assert module.syllabus(v1, "geometry", "sft", "short") == {"train": "sft"}
    for method in ("league", "direct"):
        assert module.syllabus(v1, "geometry", method, "short") == {"train": "sft", "play": method}
    assert module.syllabus(v1, "contact", "sft", "short") == {"train": "sft"}
    for bad in [
        ("field", "direct", "short"),
        ("mean", "sft", "short"),
        ("contact", "league", "full"),
        ("geometry", "sft", "full"),
        ("spatial", "sft", "short"),
        ("index", "direct", "short"),
    ]:
        with pytest.raises(ValueError):
            module.syllabus(v1, *bad)
    with pytest.raises(ValueError):
        module.inputs(v1, "test", {"states": True}, set())
    with pytest.raises(ValueError):
        module.machines_feedback(v1, "validation", [])
    with pytest.raises(ValueError):
        module.prepare(v1, {}, {"test": "sft"}, "short", set())


@pytest.mark.parametrize("variant", ("geometry", "contact"))
def test_export_without_access_to_answers(tmp_path, monkeypatch, module, variant):
    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        printed = [json.loads(next(f))["prompt"] for _ in range(64)]
    fields = None
    if variant == "contact":
        fields = module.field_picker.cf.Fields.load(
            module.contacts.fit.source.DEST, sha256=module.TABLE
        )
        cfg = module.contacts.fit.settings()
    else:
        cfg = json.loads(module.export.fit.checks.CONFIG.read_bytes())
    cfg["optimization"].update(batch=8, epochs=1)
    mode = cfg["variants"][variant]
    calls = []

    def questions(archive, role):
        calls.append((role, "questions"))
        pos = ta.ROLES.index(role) * 16
        rows = [dict(id=ta.fingerprint(text), prompt=text) for text in printed[pos : pos + 16]]
        return rows, [r["id"] for r in rows]

    def labels(archive, role, rows):
        calls.append((role, "grades"))
        assert role in ("train", "play")
        return np.random.default_rng(ta.ROLES.index(role)).uniform(size=(16, ta.N, 36))

    monkeypatch.setattr(module, "read_prompts", questions)
    monkeypatch.setattr(module, "machines_feedback", labels)
    source = SimpleNamespace(sha256=module.MACHINES)
    seen = set()
    steps = module.syllabus(source, variant, "league", "short")
    training, pins = module.prepare(source, mode, steps, "short", seen, fields=fields)
    assert len(pins) == 2 and len(seen) == 32
    nets, history = module.play(cfg, variant, training, steps)
    assert sum(h["play"][0]["duels"] for h in history.values()) == 3 * 16 * 16
    if fields is None:
        player = module.export.combine(variant, nets)
    else:
        player = module.contacts.combine(variant, nets, fields)
    results = module.freeze(source, mode, seen, tmp_path, player, nets)
    assert calls == [
        ("train", "questions"),
        ("train", "grades"),
        ("play", "questions"),
        ("play", "grades"),
        ("validation", "questions"),
        ("test", "questions"),
    ]
    for role in ("validation", "test"):
        assert results[role]["sha256"] == digest(tmp_path / (role + ".json"))
        saved = json.loads((tmp_path / (role + ".json")).read_bytes())
        assert len(saved) == 16 and set(saved.values()) <= set(ta.CODES)
    if fields is not None:
        with pytest.raises(ValueError, match="static observations"):
            module.inputs(source, "test", mode, set())
    with pytest.raises(ValueError, match="Overlap"):
        module.inputs(source, "test", mode, seen)
    with pytest.raises(ValueError, match="fresh"):
        module.fit(source, tmp_path, variant, "sft", "short")


def test_real_public_machine_prompts(module):
    if not (module.V1 / "manifest.json").is_file():
        pytest.skip("Requires local Machines v1")
    archive = module.Snapshot(module.V1, sha256=module.MACHINES)
    for role in ta.ROLES:
        rows, ids = module.read_prompts(archive, role)
        assert len(rows) == len(ids) == ta.SIZES[role]
        assert "answer" not in rows[0]
        if role in ("validation", "test"):
            assert rows[0].keys() == {"id", "prompt"}
