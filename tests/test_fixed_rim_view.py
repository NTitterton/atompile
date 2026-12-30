"""Verify the offline gear explorer without a browser or simulator."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.workshop import fixed_rim_view as fv
from scripts.workshop import tooth_interactions as analyst


def decode(payload, dtype="<i2"):
    return np.frombuffer(base64.b64decode(payload, validate=True), dtype=dtype)


@pytest.fixture(scope="module")
def page():
    text = fv.OUTPUT.read_text()
    assert len(text) < 250_000 and "fetch(" not in text and "<script src" not in text
    source = Path(fv.__file__).with_suffix(".html").read_text()
    pieces = source.replace(
        "{{CREDIT}}", fv.html.escape(fv.drawing.resources.MOORE_NOTICE.read_text())
    ).split("{{FIVE}}")
    assert text.startswith(pieces[0]) and text.endswith(pieces[1])
    return json.loads(text[len(pieces[0]) : -len(pieces[1])])


def test_gear_atoms_and_edits(page):
    body = decode(page["fixed"]).reshape(9170, 4)
    links = decode(page["bonds"], "<u2").reshape(13581, 2)
    assert page["scale"] == 500 and page["mass"] == 115570736
    for option in page["options"]:
        assert sorted(option) == ["0", "3"]
        sets = [set(map(tuple, decode(entry["x"]).reshape(12, 4))) for entry in option.values()]
        for selected in (sets[0] - sets[1], sets[1] - sets[0]):
            assert sorted(int(x[0]) for x in selected) == [1] * 6 + [6] * 2
    for selection in page["choices"]:
        bands = [band[k] for band, k in zip(page["options"], selection["word"], strict=True)]
        atoms = np.vstack([body] + [decode(b["x"]).reshape(12, 4) for b in bands])
        edges = np.vstack([links] + [np.asarray(b["edges"]) for b in bands])
        assert len(atoms) == len(np.unique(atoms, axis=0)) == 9362
        assert np.array_equal(
            np.bincount(edges.ravel(), minlength=len(atoms)), np.where(atoms[:, 0] == 6, 4, 1)
        )


def test_compare_all_placements(page):
    info, fixed = fv.roster()
    doc = fv.study.sweep.verify_file(fv.TRAINING, analyst.TRAINING)
    fv.endpoints(doc, info, fixed)
    assert page["sources"][fv.TRAINING.name] == analyst.TRAINING
    assert page["sources"][fv.m.PLAN.name] == fv.SEAL
    assert page["sources"][fv.study.PICKS.name] == fv.m.WINNER
    assert page["positions"] == [0, 11, 12, 13, 15]
    assert len(page["choices"]) == 32
    for i, item in enumerate(page["choices"]):
        word = info["subsets"][i]
        assert item["word"] == word
        assert item["shift"] == pytest.approx(info["geometries"][word]["total_change_A"], abs=6e-10)
        assert item["shift"] <= 0.05
        summary = doc["subsets"][word]
        assert item["training"] == fv.compact(summary)
        assert item["training"]["high"] == summary["worst_ticks"] / (256 * 10**6)
        assert item["training"]["mean"] == summary["mean_ticks_sum"] / (256 * 10**6 * 2432)
        assert item["training"]["missed"] == item["training"]["clipped"] == 0
    walk = [0, 18, 22, 30, 31]
    scores = [page["choices"][i]["training"]["high"] for i in walk]
    assert all(a > b for a, b in zip(scores[:-1], scores[1:], strict=True))
    assert [page["choices"][i]["word"][11] for i in walk] == ["0", "3", "3", "3", "3"]
    assert page["choices"][18]["word"] == "0000000000030003"


def test_switches(page):
    for j, case in enumerate(page["choices"]):
        for bit, tooth in enumerate(page["positions"]):
            other = page["choices"][j ^ (1 << bit)]
            assert [k for k in range(16) if case["word"][k] != other["word"][k]] == [tooth]
    for label in ("training", "test"):
        if label not in page["choices"][0]:
            continue
        rows = [v[label]["high"] for v in page["choices"]]
        assert all(np.isfinite(rows)) and min(rows) > 0


def test_summary_keeps_large_totals_exact():
    x = np.full((64, 38), 256 * 6_000_000**2, np.int64)
    q = fv.summary(x, 0, 0, fv.c.torques("train"))
    assert q["mean_ticks_sum"] == int(x[0, 0]) * 64 * 38 > np.iinfo(np.int64).max
    assert q["worst"] == q["mean"] == 36_000_000
    with pytest.raises(ValueError):
        fv.summary(x[:, :37], 0, 0, fv.c.torques("train"))


def test_final_grid_if_published(page):
    if fv.scores.REPORT.name not in page["sources"]:
        assert not any("test" in item for item in page["choices"])
        return
    assert page["sources"][fv.scores.REPORT.name] == fv.digest(fv.scores.REPORT)
    review = fv.scores.check(fv.m.WINNER, fv.SEAL)
    for i, row in enumerate(page["choices"]):
        x = review["subsets"][i]
        assert row["test"] == fv.compact(x)
        assert row["test"]["high"] == x["worst_ticks"] / (512 * 10**6)
        assert row["test"]["mean"] == x["mean_ticks_sum"] / (512 * 10**6 * 2304)
