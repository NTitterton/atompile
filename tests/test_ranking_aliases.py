"""Reconcile identical texts while keeping the original physical option mapping."""

import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def aliases(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import ranking_aliases

    return ranking_aliases


def example():
    return (
        np.array([[3, 1, 0, 5, 2, 4], [2, 0, 1, 3, 4, 5]]),
        np.array([[2, 1, 0, 0, 0, 0], [3, 4, 1, 1, 1, 1]], dtype=np.float32),
        [[[0, 1], [1, 0]]],
        np.eye(2, 6, k=1),
        [3, 0],
    )


def test_canonical_tie_and_physical_remapping(aliases):
    order, scores, groups, utility, choices = example()
    got = aliases.sensitivity(order, scores, groups, utility, choices)
    assert got == dict(
        assignments=2, affected=[0, 1], original=0.0, flips=[1, 1], change=[0.5, 0.5], passes=[1, 1]
    )
    assert scores.tolist() == example()[1].tolist()
    scores[1, 1] = 2
    tied = aliases.sensitivity(order, scores, groups, utility, [3, 2])
    assert tied["flips"] == [0, 0]
    assert tied["original"] == 0.5
    assert tied["affected"] == []
    assert aliases.sensitivity(order, scores, [], utility, [3, 2])["assignments"] == 1


def test_interacting_scores(aliases):
    order, scores, groups, utility, choices = example()
    groups.append([[0, 3], [1, 2]])
    got = aliases.sensitivity(order, scores, groups, utility, choices)
    assert got["assignments"] == 4
    assert got["flips"] == [1, 1]
    assert got["affected"] == [0, 1]


@pytest.mark.parametrize("error", ["group", "reference", "position", "collapsed", "repeat", "nan"])
def test_invalid(aliases, error):
    order, scores, groups, utility, choices = example()
    if error == "group":
        groups[0].pop()
    elif error == "reference":
        choices[0] = 2
    elif error == "position":
        groups[0][1][1] = -1
    elif error == "collapsed":
        order[0, 1] = 3
    elif error == "repeat":
        groups.append(groups[0])
    else:
        scores[1, 1] = np.nan
    with pytest.raises(ValueError):
        aliases.sensitivity(order, scores, groups, utility, choices)


def test_registered(aliases):
    v = aliases.v
    doc = json.loads(aliases.OUTPUT.read_text())
    assert doc == aliases.audit(v.digest(v.k.REPORT))
    assert {v: len(x["groups"]) for v, x in doc["views"].items()} == dict(plain=3, ranked=2)
