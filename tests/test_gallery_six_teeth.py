"""The six-tooth demo replays the same masks and integer credits as the study."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import gallery_six_teeth as gallery

study = gallery.study


def fixture():
    plan = json.loads(study.PLAN.read_bytes())
    rng = np.random.default_rng(73901)
    raw = {}
    for index, w in enumerate(plan["words"]):
        raw[w] = {}
        for n, k in enumerate(study.STEPS):
            if index == 1:
                masks = (0,) * 5
            elif index == 2:
                masks = (2**128 - 1,) * 5
            else:
                masks = tuple(
                    sum(1 << i for i, v in enumerate(rng.random(128)) if v < 0.95) for _ in range(5)
                )
            survivors = study.f.score.combined(masks).bit_count()
            values = np.full((survivors, 3), 1_000_000, dtype=np.int64)
            values[:, 2] = rng.integers(320_000, 900_000, size=survivors)
            raw[w][k] = study.f.score.Result(masks, values, f"{1 + 2 * index + n:064x}").pack()
    plan["inputs"] = study.d.stamp({w: data for w, data in raw.items() if plan["sources"][w]})
    return plan, raw, study.grade(plan, raw)


def test_full_replay_includes_empty_and_full_mask():
    plan, raw, results = fixture()
    doc = gallery.pack(plan, raw, results)
    assert doc["drawings"] == raw
    assert doc["scores"][plan["words"][1]]["mask"] == "0" * 32
    assert doc["scores"][plan["words"][2]]["mask"] == "f" * 32
    assert sum(g["paths"]["orders"] for g in doc["groups"].values()) == 726
    assert len(study.d.encode(doc)) < gallery.LIMIT
    assert doc["groups"] == results["groups"]


@pytest.mark.parametrize("fault", ["site", "wheel", "energy", "order", "credit", "step", "cut"])
def test_no_inconsistent_exports(fault):
    plan, raw, results = fixture()
    target = plan["queue"][-1]
    if fault == "site":
        plan["groups"]["league"]["sites"].reverse()
    elif fault == "wheel":
        raw.pop(target)
    elif fault == "energy":
        raw[target]["1.25fs"][1] = ""
    elif fault == "order":
        results["groups"]["league"]["paths"]["counts"]["count"] += 1
    elif fault == "credit":
        results["scores"][target]["credit"] += 1
    elif fault == "step":
        results["separate"][target]["5fs"]["survived"][2] += 1
    elif fault == "cut":
        results["groups"]["local"]["sites"][0]["last"]["gain"] += 1
    with pytest.raises(ValueError):
        gallery.pack(plan, raw, results)


def test_reader_and_editor_are_separate():
    view = Path("site/six-teeth.html").read_text()
    play = Path("site/two-cuts.html").read_text()
    for f in gallery.ASSETS:
        assert f'src="{f.name}"' in view
    assert 'src="teeth.js"' not in view
    for name in ("brake-record.js", "tooth-records.js", "tooth-effects.js", "six-teeth.js"):
        assert name in view and name not in play


def test_gallery_sources_remain_bound_to_the_recorded_public_results():
    receipt = json.loads(gallery.NOTE.read_bytes())
    for file in gallery.FILES:
        assert gallery.digest(file) == receipt["sources"][str(file)]
    assert gallery.digest(Path(gallery.__file__)) == receipt["program"]
    assert gallery.digest(gallery.OUT) == receipt["sha256"]
    raw = gallery.OUT.read_bytes()
    assert len(raw) == receipt["bytes"] <= gallery.LIMIT
    assert raw.startswith(gallery.PREFIX) and raw.endswith(b";\n") and b"<" not in raw
    book = json.loads(raw[len(gallery.PREFIX) : -2])
    assert "fixture" not in book
    assert book["result"] == receipt["sources"][str(study.RESULT)]
    assert book["decision"] is receipt["decision"]
    assert len(book["drawings"]) == receipt["wheels"] == 69
    assert receipt["orders"] == 720 + 2 + 2 + 2
    assert receipt["launches"] == 69 * 2 * 5 * 128
    assert receipt["distinct_new"] == 40
    assert {k: v["full"] for k, v in book["groups"].items()} == receipt["groups"]
