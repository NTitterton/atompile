"""Count physical settings separately from token frequencies."""

import gzip
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears.turn_arrays import CODES


@pytest.fixture
def choices(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("coordinate_choices")


def questions():
    with gzip.open("examples/drive/cycle-questions.jsonl.gz", "rt") as f:
        initial = json.loads(next(f))
    offset = dict(initial, prompt=initial["prompt"].replace("80.85+", "81.35+"))
    return [initial, offset, offset]


def test_count_positions(choices):
    rows = questions()
    idx = np.array([CODES.index(k) for k in ["102", "002", "102"]])
    entry = choices.pose_stats(rows, {"model": idx})["model"]["S8-H16"]
    # Move 102 at the first spacing equals 002 on the shifted window.
    assert entry == dict(
        requests=3,
        poses=2,
        codes=2,
        code_pose_pairs=3,
        poses_with_multiple_codes=1,
        codes_with_multiple_poses=1,
        most_frequent_pose=2,
        most_frequent_code="102",
        frequency=2,
    )
    assert choices.pose_stats(rows[:1], {"m": idx[:1]})["m"]["S8-H16"]["poses"] == 1


def test_legal_codes_and_mesh(choices):
    rows = questions()
    for idx in [np.array([0]), np.array([1, 0, -1]), np.array([75, 0, 0]), np.ones(3)]:
        with pytest.raises(ValueError, match="legal"):
            choices.pose_stats(rows, {"model": idx})
    with pytest.raises(ValueError, match="mesh"):
        choices.pose_stats([dict(rows[0], mesh="B8-S8")], {"model": np.array([1])})


def test_validation_only(choices):
    with pytest.raises(ValueError, match="validation"):
        choices.score(None, [dict(cohort="reserved")], {})
