"""Rebuild both reward tables and guard the held-out sample."""

import numpy as np
import pytest

from atompile import reward_steps as r
from atompile.fetch import digest
from nanollm.workshop import reward_steps as tool


def test_subset():
    spec = r.settings()
    doc, a = r.practice()
    assert doc["launches"] == 4_915_200 and doc["completions"] == 3840
    assert doc["indices"] == sorted(set(doc["indices"]))
    assert not np.any(a % 2)
    train = r.p.design(spec["sources"][str(r.d.PLAN)])["train"]
    chosen = r.select(train, 270102101)
    assert chosen == doc["indices"]
    assert [train[i] for i in chosen] == doc["drawings"]
    assert r.select(train, 270102102) != chosen
    with pytest.raises(ValueError):
        r.select(train[:-1] + train[:1], 270102101)
    repeated = doc["drawings"].copy()
    bad = r.d.holes(repeated[0])
    other = next(i for i in range(1, len(repeated)) if r.d.holes(repeated[i]) == bad)
    repeated[other] = repeated[0]
    with pytest.raises(ValueError):
        r.words(repeated, r.N)


def entry(cases):
    mask = sum(1 << i for i in cases)
    data = np.array([[1_000_000, v, v] for _, v in sorted(cases.items())], np.int64).reshape(-1, 3)
    return r.score.Result((r.score.ALL,) * 4 + (mask,), data, "a" * 64)


def test_opening_units_and_intersection():
    left = entry({0: 10, 7: 9, 8: 10, 16: 100, 127: 7})
    right = entry({1: 8, 7: 8, 8: 10, 15: 90, 127: 3})
    assert r.joint(left, right).tolist() == [17, 20] + [0] * 13 + [10]
    assert not np.any(r.joint(left, entry({})))
    assert r.joint(left, left).tolist() == [38, 20, 200] + [0] * 12 + [14]
    assert r.joint(left, right).sum() == r.score.dual(left, right)["credit"]


def test_ranks_keep_ties_distinct():
    a = np.zeros(r.SHAPE, np.int64)
    b = a.copy()
    a[1:, 1, :] = 4
    b[1:, 2, :] = 4
    a[0, 1, :] = 1
    report = r.compare(a, b)
    assert report["same"] == 0 and report["tied"] == 1
    assert report["fine_loss"] == 239 * 4 * 16
    assert report["fine_ranks"]["2"] == 239
    assert report["coarse"]["unique"] == 240 and report["fine"]["unique"] == 239
    with pytest.raises(ValueError):
        r.compare(a, b.astype(float))
    b[-1, -1, -1] = r.SCALE + 1
    with pytest.raises(ValueError):
        r.compare(a, b)


def test_order():
    patterns = set()
    for seed in r.p.SEEDS:
        for epoch in range(8):
            a = r.order(seed, epoch)
            assert len(a) == 15 and all(len(b) == 16 for b in a)
            flat = tuple(i for b in a for i in b)
            assert sorted(flat) == list(range(240))
            patterns.add(flat)
    assert len(patterns) == 24
    with pytest.raises(ValueError):
        r.order(r.p.SEEDS[0], 8)


def test_worker_bounds_and_bad_inputs(tmp_path):
    w = r.d.REFERENCE
    for phase, words, n in [
        ("measure", [w, w], 4),
        ("repeat", [], 2),
        ("measure", [w], 0),
        ("measure", [w], True),
        ("grade", [w], 2),
    ]:
        with pytest.raises(ValueError):
            tool.measure(phase, words, {}, tmp_path, tmp_path / "fields", n, 0)
    with pytest.raises(ValueError):
        r.matrix([], {})


def test_resumable_queue(tmp_path, monkeypatch):
    words = [r.d.REFERENCE] + [format(i, "016b") for i in range(1, 7)]
    monkeypatch.setattr(tool.runner.f, "fields", lambda p: None)
    monkeypatch.setattr(tool.search.x, "params", lambda w, rebuild: w)
    monkeypatch.setattr(tool.search.x, "reduce_fields", lambda *args: None)
    monkeypatch.setattr(tool.runner, "control", lambda *args: None)
    from types import SimpleNamespace

    monkeypatch.setattr(
        tool.search.m.f.shutil, "disk_usage", lambda _: SimpleNamespace(free=2_000_000_000)
    )
    hits = []

    def simulate(w, table, params, reverse):
        assert w == params
        hits.append((w, reverse))
        return {k: entry({10: 123}).pack() for k in r.STEPS}

    monkeypatch.setattr(tool.runner, "evaluate", simulate)
    args = (words, {"sample": True}, tmp_path / "trial", tmp_path / "fields", 2, 1.0)
    with pytest.raises(ValueError, match="Insufficient reserve"):
        tool.measure("measure", *args[:-1], 2.0, limit=3)
    tool.measure("measure", *args, limit=3)
    assert len(hits) == 3
    with pytest.raises(ValueError):
        tool.measure("repeat", *args)
    tool.measure("measure", *args)
    tool.measure("repeat", *args)
    assert len(hits) == 14 and len(set(hits)) == 14
    assert len(tool.fine.collect(args[2], words, args[1])) == 7
    with pytest.raises(ValueError):
        tool.fine.collect(args[2], words, {})


def test_practice_register():
    if not r.PRACTICE.exists():
        pytest.skip("Practice panel pending")
    doc, v = r.locked(digest(r.PRACTICE))
    assert doc["payoffs"] == r.signature(v)


def test_new_drawings():
    if not r.QUESTIONS.exists():
        pytest.skip("New questions pending the Eight Moves paths")
    pin = digest(r.QUESTIONS)
    result = r.d.read(r.QUESTIONS, pin)
    forms = r.fresh(pin)
    assert len(forms) == 480
    assert r.unseen(result["previous"], *tool.history.exclusions()) == result
    assert result["rotations"] == 7680


def test_complete_tables():
    if not r.RESULT.exists():
        pytest.skip("Second traversal pending")
    pin = digest(r.RESULT)
    training, coarse, fine = r.games(pin)
    assert len(training["drawings"]) == 240
    assert r.compare(coarse, fine) == r.d.read(r.RESULT, pin)["comparison"]
