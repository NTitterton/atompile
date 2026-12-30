"""Rebuild complete trimming paths and fail closed on partial inventories."""

import gzip
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile import trimmed_gears as m


@pytest.fixture(scope="module")
def runs():
    file = Path("reports/edge-trimming-search.json.gz")
    if not file.exists():
        pytest.skip("Run the trimming search first")
    with gzip.open(file, "rb") as f:
        return json.load(f)


def records(history):
    for row in history:
        for i, child in enumerate(row["options"]):
            yield dict(
                step=row["step"],
                before=row["before"],
                option=i,
                selected=row["pick"] == i,
                saving_mDa=m.e.saved(child["chain"]),
                caps=child.get("caps"),
                k_A2=child.get("k_A2"),
                chain=child["chain"],
                status=child["status"],
            )


def db(items):
    return SimpleNamespace(batches=lambda *args: [SimpleNamespace(to_pylist=lambda: items)])


@pytest.mark.parametrize("key", m.e.PLANS)
def test_steps(runs, key):
    seq = list(records(runs[key]))
    assert len(seq) == m.COUNTS["cuts"][key]
    assert m.proposals(db(seq), key) == runs[key]


def test_step_order(runs):
    seq = list(records(runs["weakest"]))
    one, two = seq[:2]
    assert one["step"] == two["step"] == 0
    for key, val in (
        ("option", 0),
        ("before", "another"),
        ("step", 4),
        ("saving_mDa", 1),
        ("selected", 1),
    ):
        changed = deepcopy(two)
        changed[key] = val
        with pytest.raises(ValueError):
            m.proposals(db([one, changed]), "weakest")
    with pytest.raises(ValueError):
        m.proposals(db(seq), "gold")


def test_rejected_moves(runs):
    seq = list(records(runs["mean"]))
    for key, val in (("selected", True), ("k_A2", [2.0] * 4), ("caps", 8)):
        edits = deepcopy(seq)
        row = next(r for r in edits if r["status"] != "measured")
        row[key] = val
        with pytest.raises(ValueError):
            m.proposals(db(edits), "mean")
    with pytest.raises(ValueError):
        list(m.points(None, {"study": "original"}))
