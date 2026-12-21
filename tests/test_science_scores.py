"""Recheck task and source breakdowns without the model weights or raw corpus."""

import csv
import importlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("science_scores")


def test_exact_shuffled_expectation(audit):
    keys = "ABCAB"
    choices = "CBCAB"
    exact = np.mean(
        [sum(x == y for x, y in zip(keys, p, strict=True)) for p in permutations(choices)]
    )
    assert audit.expected(keys, choices) == pytest.approx(exact)
    assert audit.expected("ABA", "AAA") == 2
    with pytest.raises(ValueError):
        audit.expected(["A"], ["B", "C"])


def test_model_scores_by_source(audit):
    def load(p):
        return json.loads((audit.PROJECT / p).read_bytes())

    raw = load("science-scores.json")
    table = audit.PROJECT / "science-scores.csv"
    assert raw["snapshot"] == load("snapshots.json")["snapshots"]["atompile"]["sha256"]
    assert raw["csv_sha256"] == digest(table)
    assert raw["placement"] == digest(audit.PROJECT / "placement.json")
    assert raw["sources"] == digest(audit.PROJECT / "science-sources.csv")
    assert raw["corrections"] == digest(audit.PROJECT / "force-sensitivity.json")
    with table.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == raw["cells"] == 135
    assert len({(r["source"], r["task"]) for r in rows}) == len(rows)
    assert len({r["source"] for r in rows}) == raw["test_sources"] == 35
    assert sum(int(r["test"]) for r in rows) == raw["questions"] == 2502
    assert sum(int(r["corrected"]) for r in rows) == raw["corrected"] == 3
    expected = load("continuation-science.json")
    for source, n in expected["test"]["sources"].items():
        assert sum(int(r["test"]) for r in rows if r["source"] == source) == n
    for name in audit.POLICIES:
        model = load("placement.json")["results"][name]
        assert raw["predictions"][name] == model["predictions_sha256"]
        for task, d in raw["tasks"].items():
            items = [r for r in rows if r["task"] == task]
            n = d["test"]
            assert n == model["tasks"][task]["count"] == sum(int(r["test"]) for r in items)
            assert d["continuation_train"] == expected["train"]["tasks"][task]
            assert d["frequent_correct"] == d["gold_histogram"][d["frequent"]]
            assert d["train_histogram"][d["frequent"]] == max(d["train_histogram"].values())
            assert len(items) == d["sources"]
            for key in (
                name + "_correct",
                name + "_raw_correct",
                "gained",
                "lost",
                "frequent_correct",
            ):
                assert sum(int(q[key]) for q in items) == d[key]
            assert d["self_play_correct"] - d["supervised_correct"] == d["gained"] - d["lost"]
            assert sum(float(r[name + "_shuffled"]) for r in items) == pytest.approx(
                d[name + "_by_source_shuffled"]
            )
            assert d[name + "_raw_correct"] / n == pytest.approx(model["tasks"][task]["accuracy"])
            assert d["uniform_expected"] == pytest.approx(n / d["choices"])
            if task != "force":
                assert d[name + "_correct"] == d[name + "_raw_correct"]
        aligned = load("force-sensitivity.json")["models"][name]["eligible_original"]
        assert raw["headline"][name + "_correct"]["equal_task_accuracy"] == pytest.approx(
            aligned["science"]
        )
    assert raw["tasks"]["phonon"]["self_play_histogram"] == {"A": 42}
    assert raw["tasks"]["force"]["self_play_correct"] == 90
    assert raw["tasks"]["force"]["self_play_raw_correct"] == 91
    assert raw["tasks"]["population"]["sources"] == 1
    assert raw["headline"]["self_play_correct"]["correct"] == 1339


def test_changed_wrong_options(audit):
    common = dict(
        group="x",
        task="example",
        menu=list("ABC"),
        frequent="B",
        raw="A",
        answer="B",
        pretrained="A",
        pretrained_probability=0.4,
        supervised_probability=0.8,
        self_play_probability=0.7,
    )
    items = [dict(common, supervised=p, self_play=q) for p, q in ("AB", "CB", "CA", "BA")]
    d = audit.metrics(items)
    assert (d["changed"], d["gained"], d["lost"]) == (4, 2, 1)
    assert d["corrected"] == 4 and d["pretrained_raw_correct"] == 4 and d["pretrained_correct"] == 0
    with pytest.raises(ValueError):
        audit.metrics([*items, dict(items[0], task="other")])
