"""Recover a chosen subset and follow a path without training or a simulator."""

from __future__ import annotations

import copy
import json
from itertools import permutations

import numpy as np
import pytest

from atompile import tooth_subsets as paths

s = paths.s
score = paths.game.scores


def sample(mask, value):
    return score.Result(
        (mask, *[score.ALL] * 4),
        np.asarray([[1_000_000, 850_000, value]] * mask.bit_count(), dtype=np.int64).reshape(-1, 3),
        "5" * 64,
    )


def drawing():
    w = "0" * 16
    a = paths.game.screen(w, sample(1 | (1 << 127), 600_000))
    b = paths.game.screen(w, sample(2 | (1 << 127), 600_001))
    for item in (a, b):
        del item["drawing"]
    return dict(drawing=w, short=a, fine=b)


def test_start_uses_both_masks(monkeypatch):
    row = drawing()

    def rows(db, table, split):
        assert table == "drawings" and split == "recorded"
        return [row]

    monkeypatch.setattr(paths.joined, "rows", rows)
    w = row["drawing"]
    last = paths.start(None, w, 127)
    assert last["numerator"] == 1_200_001 and last["divisor"] == 2_000_000
    assert last["opening"] == 15 and last["robust"]
    assert last["steps"]["1.25fs"]["micro_eV"]["uniform"] == 600_001
    for i in (0, 1, 2):
        q = paths.start(None, w, i)
        assert q["numerator"] == 0 and not q["robust"]
    assert paths.start(None, w, 0)["steps"]["5fs"]["all_five"]
    assert paths.start(None, w, 0)["steps"]["1.25fs"]["micro_eV"] is None
    for i in (False, 1.0, "0", 128, -1):
        with pytest.raises(ValueError):
            paths.start(None, w, i)


def test_start_rows_validate_integer_grade():
    a = drawing()
    for bad in ({"credit": 7}, {"robust": 1}, {"starts": [0]}, {"drawing": "0" * 16}):
        row = copy.deepcopy(a)
        row["short"].update(bad)
        with pytest.raises(ValueError):
            paths.recover(row)


@pytest.fixture(scope="module")
def synth():
    plan = json.loads(s.PLAN.read_bytes())
    words = plan["words"]

    # The toy transition loses one start and gains a different one, at constant work.
    def fake(i):
        return dict(
            robust=1, credit=1_000_000, score=1_000_000 / s.UNIT, mask=f"{1 << (i % 2):032x}"
        )

    scores = {w: fake(i) for i, w in enumerate(words)}
    data = dict(scores=scores, groups={k: s.explain(g, scores) for k, g in plan["groups"].items()})
    db = {
        name: list(fn(plan, data))
        for name, fn in zip(
            paths.FIELDS[1:], (paths.member_rows, paths.edge_rows, paths.order_rows), strict=True
        )
    }
    return plan, data, db


def test_paths_do_not_count_replacements_as_preserving_starts(synth):
    plan, results, db = synth
    for k, target in paths.sizes().items():
        if k in db:
            assert len(db[k]) == target["recorded"]
    for role, info in plan["groups"].items():
        rows = [r for r in db["orders"] if r["role"] == role]
        assert [r["sites"] for r in rows] == [list(p) for p in permutations(info["sites"])]
        for field in ("counts", "matched"):
            assert sum(r[field] for r in rows) == results["groups"][role]["paths"][field]["count"]
        assert all(r["first_count_or_score"] is None for r in rows)
        assert all((r["first_loss_or_score"] is None) == r["matched"] for r in rows)
        for site in results["groups"][role]["sites"]:
            edges = [r for r in db["edges"] if r["role"] == role and r["site"] == site["site"]]
            assert sum(r["orders"] for r in edges) == len(rows)
            for key, total in site["sums"].items():
                assert sum(x[key] * x["orders"] for x in edges) == total
    assert any(r["counts"] and not r["matched"] for r in db["orders"])


def test_member_and_sequence_lookup(monkeypatch, synth):
    plan, _, db = synth

    def rows(values, table, split):
        assert split == "recorded"
        return iter(values[table])

    monkeypatch.setattr(paths.joined, "rows", rows)
    assert paths.load(db)["drawing"] == plan["groups"]["league"]["final"]
    assert paths.load(db, keep=[11, 0])["drawing"] == paths.load(db, "learned")["drawing"]
    assert paths.load(db, keep=[])["drawing"] == s.REF
    for keep in ([1], [-1], [False], [11, 11], [11, "0"]):
        with pytest.raises(ValueError):
            paths.load(db, keep=keep)
    with pytest.raises(ValueError):
        paths.load(db, "unknown")
    result, steps = paths.follow(db, "search", [9, 7])
    assert steps[0]["cut"] == "3" and steps[0]["edited"] == steps[1]["drawing"]
    assert result["subsets"] == [0, 2, 3]
    for seq in ([9, 9], [9], [7, 0], [True, 9]):
        with pytest.raises(ValueError):
            paths.follow(db, "search", seq)
    bad = copy.deepcopy(db)
    bad["members"][-1]["kept"] = []
    with pytest.raises(ValueError):
        paths.load(bad, "local")
    bad["edges"].append(bad["edges"][-1])
    with pytest.raises(ValueError):
        paths.follow(bad, "local", [2, 9])


def test_evidence_requires_a_pin_and_expected_sizes(monkeypatch):
    with pytest.raises(ValueError):
        paths.evidence(sha256="not-a-manifest")

    class Snapshot:
        def __init__(self, root, sha256):
            self.counts = {"orders": {"recorded": 1}}

    monkeypatch.setattr(paths.joined, "Snapshot", Snapshot)
    with pytest.raises(ValueError, match="inventory"):
        paths.evidence(sha256="4" * 64)
