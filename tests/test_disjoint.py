"""Check the score-free matching, exported prompts and exact overlap accounting."""

import argparse
import importlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import disjoint as dj
from nanollm.gears import turn_exam as exam


@pytest.fixture
def menu(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("disjoint_menu")


def test_collision_groups_and_partial_overlap(menu):
    motions = np.array(
        [
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            [[8, 1, 2, 3], [9, 10, 11, 12]],
        ]
    )
    seen = np.zeros(13, bool)
    shape, row, action, group = menu.graph(motions, seen)
    assert shape == (2, 3)
    assert group.tolist() == [0, 1, 0, 2]
    assert menu.capacity(shape, row, group, 1) == (2, None)
    assert menu.capacity(shape, row, group, 2) == (3, dict(requests=[0, 1], groups=3))
    ids = ["left", "right"]
    actual = menu.allocate(ids, shape, row, action, group, 1).ravel().tolist()

    def objective(m):
        return sum(menu.cost(r, dj.ta.CODES[c]) for r, c in zip(ids, m, strict=True))

    assert actual == min(([0, 1], [1, 0], [1, 1]), key=objective)
    seen[[0, 1, 2, 3]] = True
    assert menu.exposure.profile(motions, seen)["familiar_cases_per_placement"] == [2, 0, 0, 1, 1]
    assert menu.graph(motions, seen)[2].tolist() == [1, 1]
    seen[:] = False
    motions[0, 0, 0] = 9
    with pytest.raises(ValueError, match="conflict"):
        menu.graph(motions, seen)


def test_maximum_slot_count_matches_exhaustive_search(menu):
    rng = np.random.default_rng(173)
    for _ in range(20):
        rows, groups = np.nonzero(rng.random((4, 6)) < 0.5)
        flow, witness = menu.capacity((4, 6), rows, groups, 2)
        bounds = []
        for subset in itertools.product((False, True), repeat=4):
            used = np.isin(rows, np.flatnonzero(subset))
            bounds.append(len(set(groups[used])) + 2 * (4 - sum(subset)))
        assert flow == min(bounds)
        assert (flow < 8) == (witness is not None)


def test_cli_and_strict_codes(tmp_path):
    parser = argparse.ArgumentParser()
    exam.configure(parser)
    out = str(tmp_path / "blind.jsonl")
    ans = str(tmp_path / "answers.json")
    exam.run(parser.parse_args(["export", "--disjoint", out]))
    rows = dj.questions()
    blind = [json.loads(line) for line in Path(out).read_bytes().splitlines()]
    assert len(rows) == len(blind) == 336
    assert blind == [{k: r[k] for k in ("id", "prompt", "codes")} for r in rows]
    allowed = dj.mask(rows)
    assert allowed.shape == (336, 75) and (allowed.sum(-1) == 7).all()
    with pytest.raises(FileExistsError):
        dj.write(out, prompts=True)
    with pytest.raises(ValueError, match="--code"):
        exam.run(parser.parse_args(["choose", "--disjoint", "--code", "220", ans]))
    exam.run(parser.parse_args(["choose", "--disjoint", "--policy", "short-league", ans]))
    idx = dj.parse(Path(ans).read_bytes(), rows)
    assert allowed[np.arange(len(rows)), idx].all()
    scores = exam.models.load("short-league").predict([r["prompt"] for r in rows])
    for p, yes, i in zip(scores, allowed, idx, strict=True):
        assert i == max(np.flatnonzero(yes), key=lambda j: np.round(p[j], 10))
    default = dj.decisions(rows)
    assert (dj.parse(json.dumps(default), rows) == allowed.argmax(-1)).all()
    default[rows[0]["id"]] = dj.ta.CODES[(~allowed[0]).argmax()]
    with pytest.raises(ValueError, match="outside"):
        dj.parse(json.dumps(default), rows)
    with pytest.raises(ValueError, match="different"):
        dj.mask([dict(rows[0], codes=["000"] * 7)])


def test_rounding_and_masks():
    flags = np.arange(dj.ta.N)[None, :] > 9
    scores = np.ones_like(flags, float)
    scores[0, :10] = 2.0
    scores[0, 12] += 1e-12
    assert dj.select(scores, flags).tolist() == [10]
    scores[0, 12] += 1e-9
    assert dj.select(scores, flags).tolist() == [12]
    with pytest.raises(ValueError):
        dj.select(scores, np.zeros_like(flags))
    scores[0, 2] = np.nan
    with pytest.raises(ValueError):
        dj.select(scores, flags)


def test_recover_disjoint_schedule(menu):
    if not menu.menu.MACHINES.exists():
        pytest.skip("Requires the AtomPile Machines snapshot")
    report = menu.build(menu.menu.MACHINES, menu.exposure.ROOT)
    assert report == json.loads(dj.MENU.read_bytes())
    assert len(report["certificate"]["ids"]) == 39
    assert report["certificate"]["groups"] == 305
    assert report["maximum_slots"] == 2681
    assert report["trajectories"] == 9408
