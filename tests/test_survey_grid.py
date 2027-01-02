"""A tie anywhere closes that candidate only, without changing the search."""

from __future__ import annotations

from copy import deepcopy

import pytest

from atompile import survey_grid as m
from atompile.fetch import digest


def sample(counts=(82, 82), ratios=(0.01, 0.01)):
    cfg = m.settings()

    def profile(n):
        return dict(robust=n, steps={k: {"robust": n + 1} for k in m.loads.PANELS})

    doc = dict(
        reference=m.grid.REF,
        profiles={},
        joint={},
        evaluation={},
        control_profile=profile(81),
        nominations=dict(m.ENTRIES),
        version="survey-contact-1",
        finalists=cfg["sources"][str(m.earlier.survey.REPORT)],
        protocol=m.earlier.survey.PIN,
        prior=cfg["sources"][str(m.grid.two.OUT)],
        recorded=2560,
        repeated=2560,
    )
    for (k, w), n, r in zip(m.ENTRIES.items(), counts, ratios, strict=True):
        doc["profiles"][w] = profile(n)
        comparison = dict(
            previous=81,
            current=n,
            change=n - 81,
            matched_work={
                s: dict(change=dict(uniform_fraction=v))
                for s, v in zip(m.loads.PANELS, (r, 0.02), strict=True)
            },
        )
        joint = m.grid.two.success(comparison, {s: n - 81 for s in m.loads.PANELS})
        doc["evaluation"][k] = dict(word=w, direct=n, versus_control=comparison, joint=joint)
        doc["joint"][k] = joint["both"]
    return doc


@pytest.mark.parametrize(
    ("counts", "ratios", "expected"),
    [
        ((82, 82), (0.01, 0.02), ("full", "matched")),
        ((82, 81), (0.01, 0.02), ("full",)),
        ((82, 84), (-0.01, 0.01), ("matched",)),
        ((82, 78), (0, 0.01), ()),
    ],
)
def test_separate_verdicts(counts, ratios, expected):
    doc = sample(counts, ratios)
    original = deepcopy(doc)
    plan = m.plan(doc, "a" * 64)
    assert doc == original
    assert plan["launches"] == len(expected) * 640
    assert plan["qualified"] == {k: None if k in expected else False for k in m.ENTRIES}
    assert plan["primary"] is (None if expected else False)
    jobs = m.launches(plan["entries"])
    assert len(set(jobs)) == plan["launches"] and plan["order"] == m.d.stamp(jobs)
    assert {w for w, *_ in jobs} == {m.ENTRIES[k] for k in expected}
    for w, i, j, t in jobs:
        assert t == "1fs" and m.grid.address(w, i, j, t)[0] == w


def test_unknown_wheel_and_count_changes():
    doc = sample()
    doc["nominations"]["full"] = m.grid.REF
    with pytest.raises(ValueError):
        m.selections(doc)
    doc = sample()
    doc["joint"]["matched"] = False
    with pytest.raises(ValueError):
        m.selections(doc)
    doc = sample()
    doc["profiles"][m.ENTRIES["matched"]]["steps"]["1.25fs"]["robust"] = 79
    with pytest.raises(ValueError):
        m.selections(doc)
    doc = sample()
    doc["repeated"] = 2559
    with pytest.raises(ValueError):
        m.plan(doc, "a" * 64)


def test_public_verdict():
    if not m.PLAN.exists():
        pytest.skip("Awaiting the direct comparison")
    pin = digest(m.earlier.OUT)
    expected = m.plan(m.d.read(m.earlier.OUT, pin), pin)
    assert m.d.encode(expected) == m.PLAN.read_bytes()
