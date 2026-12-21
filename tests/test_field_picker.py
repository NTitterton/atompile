"""A portable contact policy keeps its observation grid and the same legal decisions."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load, save

from atompile.fetch import digest
from nanollm.gears import contact_fields as cf
from nanollm.gears import disjoint, field_picker, turn_exam, turn_live
from nanollm.gears import turn_models as models


@pytest.mark.parametrize("name", list(models.FIELD_POLICIES))
def test_contact_choices(name):
    stage, family, step = name.split("-")
    key = family + "." + step
    source = Path(f"reports/field-{stage}")
    raw = json.loads(source.with_name(source.name + "-export.json").read_bytes())
    assert raw["table"] == digest(models.FIELD_PATH) == models.FIELD_SHA
    assert raw["predictions"] == digest(source.with_suffix(".json"))
    assert raw["policies"][key]["sha256"] == models.PLAYERS[name] == digest(models.path(name))
    with gzip.open(source.with_name(source.name + "-choices.csv.gz"), "rt") as stream:
        records = list(csv.DictReader(stream))
    for role, rows, f in [
        ("test", turn_exam.questions(), models.decisions),
        ("disjoint", disjoint.questions(), disjoint.decisions),
    ]:
        frozen = {r["id"]: r[key] for r in records if r["role"] == role}
        assert f(rows, name) == frozen
    q = turn_exam.questions()[42]
    single = models.design(q["prompt"], name)
    assert single["sha256"] == digest(models.path(name))
    assert single["ranked"][0]["code"] == next(
        r[key] for r in records if r["role"] == "test" and r["id"] == q["id"]
    )
    assert turn_live.player(name + "+screen") == (name, "screen")


def test_mismatch_grid_or_seeds(tmp_path):
    name = "short-contact-league"
    picker = models.load(name)
    path = models.path(name)
    assert picker.serialize() == path.read_bytes()
    opts = dict(fields=picker.fields, variant="contact", sha256=digest(path))
    for bad in [
        {"sha256": "0" * 64},
        {"variant": "field"},
        {"fields": cf.Fields(np.zeros_like(picker.fields.data))},
        {"fields": None},
    ]:
        with pytest.raises(ValueError):
            field_picker.FieldPicker.open(path, **{**opts, **bad})
    for k in ("layout", "grid", "field.weight", "common.bias"):
        state = load(path.read_bytes())
        if k == "layout":
            state[k][-2:] = state[k][-2:][::-1]
        elif k == "field.weight":
            state[k] = np.full_like(state[k], np.nan)
        else:
            state.pop(k)
        raw = save(state)
        file = tmp_path / k
        file.write_bytes(raw)
        bad = dict(opts, sha256=hashlib.sha256(raw).hexdigest())
        with pytest.raises(ValueError):
            field_picker.FieldPicker.open(file, **bad)


def test_empty_projection_and_requirements():
    fields = models.load("short-contact-league").fields
    q = turn_exam.questions()[0]["prompt"]
    for variant in field_picker.VARIANTS:
        weights = {k: np.zeros(s, np.float32) for k, s in field_picker.shapes(variant).items()}
        if "scale" in weights:
            weights["scale"].fill(1)
        f = field_picker.FieldPicker(variant, weights, fields)
        h = np.zeros(field_picker.ta.WIDTH, np.float32)
        if variant == "contact":
            with pytest.raises(ValueError):
                f.choose(q, hidden=h)
            answer = f.choose(q)
        else:
            with pytest.raises(ValueError):
                f.choose(q)
            answer = f.choose(q, hidden=h)
        assert answer.index == 0
        assert np.allclose(answer.probabilities, 1 / 75)
