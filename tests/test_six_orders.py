"""The balanced readout must recover physical rows after every cyclic movement."""

from __future__ import annotations

import math

import pytest

from atompile import six_orders as m


def test_controls():
    cfg = m.config()
    rows = m.questions()
    assert len(rows) == 2304
    assert all(rows[i]["order"] == i // 384 for i in range(len(rows)))
    assert [r["prompt"] for r in rows[:384]] == [q["prompt"] for q in m.first.questions()[:384]]
    for i, row in enumerate(rows[:384]):
        assert all(
            m.rotate(rows[i + k * 384]["prompt"], (6 - k) % 6) == row["prompt"] for k in m.ORDERS
        )
        assert len(set(r["prompt"] for r in rows[i::384])) == 6
    first = next(q for q in rows if q["event"] == "repair")
    assert "Draft outcomes" in first["prompt"]
    assert (
        m.rotate(first["prompt"], 2).split("Draft outcomes")[1]
        == first["prompt"].split("Draft outcomes")[1]
    )
    prev, measures = m.history(cfg)
    assert prev["count"] == 18816 and len(measures["ids"]) == 672


@pytest.mark.parametrize(
    "raw",
    (
        "A x\nB y\n",
        "A x\nB y\nC z\nD w\nE v\nG u",
        "A x\nB y\nC z\nD w\nE v\nF u\n" * 2,
        "A x\nB y\nC z\nD w\nE v\nF ",
    ),
)
def test_ambiguous(raw):
    with pytest.raises(ValueError):
        m.rotate(raw, 0)


@pytest.mark.parametrize("k", (-1, True, 6, 3.0, "0"))
def test_order(k):
    with pytest.raises(ValueError):
        m.rotate("irrelevant", k)
    with pytest.raises(ValueError):
        m.align([0.0] * 6, k)


def test_fixed_letter():
    g = m.combine([[1.0, 3.0, 4.0, 2.0, 8.0, 5.0]] * 6)
    assert g["letters"] == [4] * 6 and g["physical"] == [4, 5, 0, 1, 2, 3]
    assert g["ties"] == 6 and g["choice"] == 0
    assert math.isclose(g["probability"], 1 / 6)
    assert m.diagnostic([g])["top_ties"] == 1
    assert m.diagnostic([g])["constant_letter"] == 1


def test_unique_design_offsets():
    for j in m.ORDERS:
        scores = [
            [float(50 * i + int((i + k) % 6 == j) - 11 * k) for i in m.ORDERS] for k in m.ORDERS
        ]
        r = m.combine(scores)
        assert r["ties"] == 1 and r["choice"] == j
        assert r["letters"] == [5] * 6
        assert r["probability"] == m.s.probability([float(t == j) for t in m.ORDERS])
        unbiased = [[float((t + k) % 6 == j) for t in m.ORDERS] for k in m.ORDERS]
        chosen = m.combine(unbiased)
        assert chosen["physical"] == [j] * 6
        assert m.diagnostic([chosen])["same_option"] == 1
        assert chosen["probabilities"] == [chosen["probability"]] * 6


def test_wrong_shape_and_scores():
    z = [[0.0] * 6] * 6
    for v in [
        z[:-1],
        z + [z[0]],
        z[:-1] + [[1.0, 0.0]],
        z[:-1] + [[math.nan] * 6],
        z[:-1] + [[0.1] * 6],
    ]:
        with pytest.raises(ValueError):
            m.combine(v)


def test_earlier_scores_are_required():
    cfg = m.config()
    rows = m.questions()
    _, prev = m.history(cfg)
    old = {tuple(k): j for j, k in enumerate(prev["ids"])}
    panels = {}
    for key, source in prev["scores"].items():
        panels[key] = []
        for r in rows:
            lookup = ("rotated" if r["order"] == 3 else "original", r["id"])
            panels[key].append(
                source[old[lookup]] if lookup in old and r["order"] in [0, 3] else [0.0] * 6
            )
    data = dict(ids=[[q["order"], q["id"]] for q in rows], scores=panels)
    result = m.validate(data, cfg, rows)
    assert result["controls"] == 112896 and result["decisions"] == 64512
    panels["base"][0] = [0.0] * 6
    with pytest.raises(ValueError, match="Original"):
        m.validate(data, cfg, rows)
