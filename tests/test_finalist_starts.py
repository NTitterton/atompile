"""Check all 15-brake verdicts, earlier coverage and split launch lookup."""

from __future__ import annotations

import pytest

from atompile import finalist_starts as m


def panel():
    """Use a failed last row on the finest level and a distinct earlier failure."""
    bands = {}
    for w in m.NAMES.values():

        def cell(i, j, k):
            passed = not (j == 4 and ((i == 127 and k == 2) or (i == 3 and k == 0)))
            return dict(ok=passed, supply_eV=10 * j + i, uniform_eV=j / 2)

        bands[w] = [
            {
                step: {case: cell(i, j, k) for i, case in enumerate(m.loads.CODE)}
                for k, step in enumerate(m.grid.ORDER)
            }
            for j in m.loads.STEPS
        ]
    prior = {(m.grid.REF, 2, j, "1fs") for j in (0, 2, 4)}
    return list(m.coverage(bands, prior))


def test_separate_launches_from_complete_panels(monkeypatch):
    coverage = panel()

    def rows(values, name, split):
        assert name == "coverage" and split == "recorded"
        yield from values

    monkeypatch.setattr(m.joined, "rows", rows)
    assert len(coverage) == 640
    assert sum(v["passed"] for v in coverage) == 5 * 126
    for role in m.NAMES:
        before = list(m.matched(coverage, role))
        assert sum(v["before"] for v in before) == 127
        assert before[2]["prior_mask"] == (21 if role == "uniform" else 0)
        assert before[3]["pattern"] == "011"
        assert before[3]["masks"] == [15, 31, 31]
        assert before[3]["supply_eV"] == [None, 115, 115]
        assert before[127]["pattern"] == "110"
        assert before[127]["masks"] == [31, 31, 15]
        assert before[127]["uniform_eV"] == [5, 5, None]
        assert not before[127]["passed"] and before[127]["before"]
    with pytest.raises(ValueError):
        list(m.matched(coverage, "candidate"))
    with pytest.raises(ValueError):
        list(m.matched(coverage[1:]))
    with pytest.raises(ValueError):
        list(m.matched([coverage[0]] + coverage))
    for bad in (dict(passed=False), dict(masks=[True] * 3), dict(pattern="001")):
        with pytest.raises(ValueError):
            list(m.matched([{**coverage[0], **bad}, *coverage[1:]]))


def test_launch_lookup_reads_the_relevant_splits_only(monkeypatch):
    def rows(values, name, part):
        assert name == "launches"
        yield from values[part]

    monkeypatch.setattr(m.joined, "rows", rows)
    for role, w in m.NAMES.items():
        old = m.SEGMENTS[role]
        values = {old: [], "additional": []}
        if role == "uniform":
            values["prior"] = []
        for i in (0, 127):
            for t in (5.0, 1.25, 1.0):
                for b in m.loads.LOADS:
                    part = (
                        old
                        if t > 1
                        else ("prior" if b == 925 and role == "uniform" else "additional")
                    )
                    values[part].append(dict(drawing=w, start=i, step_fs=t, brake_pN_nm=b))
        trials = m.inspect(values, role, 127)
        assert [q["step_fs"] for q in trials] == [5.0] * 5 + [1.25] * 5 + [1.0] * 5
        assert all(q["start"] == 127 for q in trials)
        assert trials[12]["source"] == ("prior" if role == "uniform" else "additional")
        lost = values["additional"].pop()
        with pytest.raises(ValueError, match="Incomplete"):
            m.inspect(values, role, 127)
        values["additional"].extend((lost, lost))
        with pytest.raises(ValueError, match="Duplicate"):
            m.inspect(values, role, 127)
    for role, i in (("league", False), ("other", 1), ("uniform", -1), ("search", 128)):
        with pytest.raises(ValueError):
            m.inspect({}, role, i)


def test_nomination_and_manifest_guard(monkeypatch):
    assert len(m.ROLES) == len(m.NAMES) == 5
    assert sum(m.PARTS.values()) == 9600
    assert sum(m.PARTS[k] for k in ("prior", "additional")) == 3200
    with pytest.raises(ValueError):
        m.evidence(sha256="x")

    class Old:
        def __init__(self, root, sha256):
            self.counts = {"coverage": {"recorded": 128}}

    monkeypatch.setattr(m.joined, "Snapshot", Old)
    with pytest.raises(ValueError):
        m.evidence(sha256="a" * 64)
    with pytest.raises(ValueError):
        m.third_parts([dict(step_fs=5.0)], {}, {})
    with pytest.raises(ValueError):
        m.require({}, {})
