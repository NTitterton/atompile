"""Check simultaneous cuts without assuming that more cuts save more carbon."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import four_cuts as rule


def test_four_cuts():
    data = Path("configs/four-cuts.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == rule.PIN
    cfg = json.loads(data)
    rule.validate(cfg)
    assert rule.GROUPS["three"][-1] == 122_000_167
    assert rule.GROUPS["four"][-1] == 121_998_151
    for k, v in (
        ("primary_group", "two"),
        ("primary_policy", "springs"),
        ("attempts", 2),
        ("torque_pN_nm", 1000),
        ("max_mDa_exclusive", 122000001),
        ("designs", list(reversed(cfg["designs"]))),
    ):
        with pytest.raises(ValueError):
            rule.validate({**cfg, k: v})


def test_neither_adjacent_nor_reused():
    paths = [(0, 1), (1, 2), (3, 4), (5, 6)]
    adj = [[1], [0, 2], [1, 3], [2, 4], [3], [6], [5]]
    assert rule.conflicts(paths, adj) == [[0, 1], [1, 2]]
    with pytest.raises(ValueError):
        rule.conflicts(paths[::-1], adj)
    parent = {"removed": [21, 27]}
    chains = [[-1, list(path)] for path in paths]
    assert rule.sites(parent, chains, [0, 2]) == [0, 1, 3, 4, 21, 27]
    for idx in ([], [0, 1], [0, 0], [2, 1], [-1], [4], [False, 1]):
        with pytest.raises(ValueError):
            rule.sites(parent, chains, idx)


def paths():
    return [tuple(range(j * 10, j * 10 + 8)) for j in range(11)]


def test_missing_combination():
    assert len(rule.choices(paths(), [], "three")) == 165
    with pytest.raises(ValueError):
        rule.choices(paths(), [[0, 1]], "three")


def test_codes_retain_physical_multiplicity():
    chains = [[-1, [2 * i, 2 * i + 1], 5, 171, 2, 45] for i in range(20)]
    panel = rule.panel(chains)
    assert len(panel.labels) == 1
    assert np.all(panel.index[0, :20] == 0)
    assert np.all(panel.index[0, 20:] == -1)
    chains[-1][0] = 1
    with pytest.raises(ValueError):
        rule.panel(chains)


def test_preserve_sign_and_diameter():
    angles = {rule.service.key(*axis): 35.0 for axis in rule.service.AXES}
    angles["26-"] = 39.0
    k = [900.0] * 4
    assert rule.minimum_margin(angles, k, k) == rule.SCALE
    assert rule.minimum_margin(angles, k, None) is None
    child = k.copy()
    child[rule.service.PAIRS.index("26")] = 877.5
    assert rule.minimum_margin(angles, k, child) == 0
    child[rule.service.PAIRS.index("26")] = 780
    assert rule.minimum_margin(angles, k, child) == -5 * rule.SCALE
    del angles["26-"]
    with pytest.raises(ValueError):
        rule.minimum_margin(angles, k, child)


def test_unresolved_springs_never_disqualify_neural_proposals():
    first = dict(paths=[0, 3], status="eligible", margin=None, carbon_sha256="a")
    second = dict(paths=[1, 2], status="eligible", margin=-1, carbon_sha256="b")
    bad = dict(paths=[0, 2], status="defect")
    rows = [first, bad, second]
    assert rule.winner([bad]) is None
    assert rule.winner(rows)["paths"] == [1, 2]
    assert rule.winner(rows, [2, 0, 1, 0])["paths"] == [0, 3]
    assert rule.winner(rows) == rule.winner(rows[::-1])
    tied = rule.winner(rows[::-1], [0, 1e-10, 0, 0])
    assert tied["paths"] == [0, 3] and tied["ties"] == 2
    with pytest.raises(ValueError):
        rule.winner(rows, [0, 1, np.nan, 3])
    altered = deepcopy(rows)
    altered[-1]["margin"] = None
    assert rule.winner(altered)["ties"] == 2
