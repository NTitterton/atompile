"""The all-action grid must reproduce the smaller five-action study exactly."""

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest


@pytest.fixture
def labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("turn_labels")


def test_known_motion_links_and_gates(labels, tmp_path):
    doc = json.loads(Path("examples/drive/cycle-play.json").read_bytes())
    item = doc["episode"]
    b = labels.rt.MovingBrief(**json.loads(item["details"]))
    strict = replace(b, support=1)
    briefs = (b, strict)
    moves, _, links = labels.menu.assignment(briefs, labels.menu.settings()[1])
    tokens = tuple(k.token for k in moves)
    data = SimpleNamespace(briefs=briefs, moves=moves, tokens=tokens, links=links)
    source = {r["token"]: r for r in doc["motions"]}
    rows = [
        source.get(
            k.token, labels.package.motion(k, dict(status="unseated", reason="example", steps=0))
        )
        for k in moves
    ]
    table = pa.Table.from_pylist(rows, schema=labels.MOTIONS)
    p, y = labels.grade(data, table)
    assert p.shape == y.shape == (2, 75, 4)
    assert np.array_equal(links[0], links[1])
    assert not np.any(p[1] & ~p[0])
    assert p[0].sum() > p[1].sum()
    check = set()
    for option in item["proposals"]:
        i = labels.ta.CODES.index(option["code"])
        for j, q in enumerate(option["trials"]):
            assert tokens[links[0, i, j]] == q["token"]
            assert p[0, i, j] == q["admissible"]
            assert y[0, i, j] == q["delivery"]
            check.add(q["token"])
    assert check == set(source)
    assert np.all(y[~p] == 0)
    summary = labels.counts(p, y)
    assert summary["grades"] == 600
    assert sum(summary["placements_by_pass_count"]) == 150
    assert labels.motion_file(tmp_path, "train", table) == labels.motion_file(
        tmp_path, "train", table
    )
    different = table.take(np.arange(len(table))[::-1].copy())
    with pytest.raises(ValueError):
        labels.grade(data, different)
    with pytest.raises(ValueError):
        labels.motion_file(tmp_path, "train", different)


def test_exact_boundaries(labels):
    v = dict(
        state=0,
        energy_error_fraction=0.005,
        delivery_fraction=1.01,
        min_r_over_sigma=0.68,
        peak_reaction_nn=4.0,
        ratio_fraction=1.04,
        peak_phase_teeth=0.3,
    )
    assert labels.gates(v, 4.0)
    for col, too_far in dict(
        state=2,
        energy_error_fraction=0.0051,
        delivery_fraction=1.01001,
        min_r_over_sigma=0.679,
        peak_reaction_nn=4.001,
        ratio_fraction=0.9499,
        peak_phase_teeth=0.301,
    ).items():
        assert not labels.gates({**v, col: too_far}, 4.0)
        assert not labels.gates({**v, col: np.nan}, 4.0)
