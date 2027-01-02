"""Public reader tests without a geometry folder or trained checkpoint."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from atompile import fine_brakes as m


def sample(live, amount):
    return m.score.Result(
        (live, *[m.score.ALL] * 4),
        np.asarray([[1_000_000, 790_000, amount]] * live.bit_count(), dtype=np.int64).reshape(
            -1, 3
        ),
        "4" * 64,
    )


def specimen():
    high = 1 << 127
    return m.Pair(
        "0012000000000000", sample(3, 0), sample(5 | high, 600_000), sample(1 | high, 600_001)
    )


def test_pair_credits_and_changes():
    p = specimen()
    assert p.joint["robust"] == 2 and p.joint["credit"] == 2_400_002
    assert p.row()["gained"] == p.row()["lost"] == 1
    late = p.start(127)
    assert late["opening"] == 15 and late["drive"] == "torque"
    assert late["both"] and late["numerator"] == 1200001 and late["divisor"] == 2000000
    assert late["fields"]["20fs"]["micro_eV"] is None and late["change"] == 1
    lost = p.start(1)
    assert lost["numerator"] == 0 and lost["change"] == -1
    assert lost["fields"]["20fs"]["all_five"] and lost["fields"]["20fs"]["credit"] == 0
    assert lost["fields"]["20fs"]["micro_eV"]["work"] == 790000
    assert p.start(2)["fields"]["5fs"]["all_five"]
    assert p.start(2)["numerator"] == 0
    assert sum(p.start(j)["numerator"] for j in range(128)) == p.joint["credit"]
    assert m.recover(p.row()).row() == p.row()


@pytest.mark.parametrize("start", [-1, 128, True, 1.0, "0", None])
def test_start_index(start):
    with pytest.raises(ValueError):
        specimen().start(start)


@pytest.mark.parametrize(
    "word", ["", "0" * 15, "0" * 17, "x" + "0" * 15, "4" * 16, "0" * 15 + "３", False]
)
def test_invalid_word(word):
    with pytest.raises(ValueError):
        m.Pair(word, *specimen().steps)


def test_reject_forged_summary():
    source = specimen().row()
    for field, entry, value in (
        ("screen", "starts", [0, 2]),
        ("short", "credit", 100),
        ("fine", "drawing", "0" * 16),
        ("joint", "mask", "f" * 32),
        ("fine", "pass_masks", ["0" * 32] * 5),
    ):
        row = copy.deepcopy(source)
        row[field][entry] = value
        with pytest.raises(ValueError):
            m.recover(row)
    with pytest.raises(ValueError):
        m.recover(source | {"gained": True})


def test_one_pair_per_orientation(monkeypatch):
    p = specimen()
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter([p.row(), p.row()]))
    with pytest.raises(ValueError, match="Repeated"):
        list(m.pairs(None))
    with pytest.raises(ValueError):
        list(m.pairs(None, "train"))


@pytest.mark.parametrize("n", [False, 0, 1081, -1, 1.0, "20"])
def test_shortlist_budget(n):
    with pytest.raises(ValueError):
        m.shortlist(None, n)


def test_budget_includes_doubles_only(monkeypatch):
    singles = [dict(edits=1, coarse_rank=i, joint_rank=i) for i in range(1, 49)]
    doubles = [dict(edits=2, coarse_rank=i, joint_rank=1081 - i) for i in range(1, 1081)]
    monkeypatch.setattr(m.joined, "rows", lambda *args: iter(singles + doubles))
    assert m.shortlist(None) == doubles[23]
    assert m.shortlist(None, 1080) == doubles[-1]
    doubles[-1]["joint_rank"] = 2
    with pytest.raises(ValueError, match="incomplete"):
        m.shortlist(None, 1)


def test_masks_require_each_physical_launch():
    word = m.d.REFERENCE
    rows = [
        dict(
            start=j,
            opening=op,
            drive=drive,
            condition=cond,
            step_fs=step,
            drawing=word,
            brake_pN_nm=brake,
            passed=(j, i, step) != (65, 2, 1.25),
        )
        for j, (op, drive, cond) in enumerate(m.d.loads.CODE)
        for i, brake in enumerate(m.d.loads.LOADS)
        for step in (5.0, 1.25)
    ]
    assert m._masks(reversed(rows), [word])[word] == m.score.ALL ^ (1 << 65)
    for replacement in ([], [rows[1]], [rows[0] | {"opening": 1}], [rows[0] | {"passed": 1}]):
        with pytest.raises(ValueError):
            m._masks([*replacement, *rows[1:]], [word])
