"""Compare physical choices with exactly the same launch credit ledger."""

import numpy as np
import pytest

from atompile import compact_scores as grade
from atompile.fetch import digest

v = grade.votes


def proposals(k):
    return {
        view: {role: {team: [k] * grade.N for team in v.previous.TEAMS} for role in grade.p.ROLES}
        for view in grade.s.VIEWS
    }


def test_paired_changes():
    cfg = v.settings(grading=True)
    q = grade.s.fresh(digest(grade.s.PLAN))
    assert cfg["questions"] == len(q) == 480
    a, b = proposals(1), proposals(0)
    credit = np.zeros((480, 16), np.int64)
    counts = np.zeros((480, 16), np.int64)
    credit[::2, 0] = 10_000_000
    counts[::2, 0] = 20
    credit[1::2, 1] = 6_000_000
    counts[1::2, 1] = 8
    result = grade.contrast(q, a, b, credit, counts)
    row = result["matched"]["shuffled"]["league"]
    assert row["net"] == result["work"]["net"] == 4_000_000 * 240
    assert row["gains"] == row["losses"] == 240
    assert row["robust"] == 12 * 240 and row["same"] == row["same_opening"] == 0
    assert result["paired"] == [10_000_000, -6_000_000] * 240
    b["standard"]["inspector"]["league"][3] = -1
    with pytest.raises(ValueError):
        grade.contrast(q, a, b, credit, counts)
    with pytest.raises(ValueError):
        grade.contrast(q, a, a, credit, counts[:, :-1])


def test_equal_controls(monkeypatch):
    # Feed the archived masked decisions into both sides as an identity check.
    before = grade.d.read(grade.s.PRED, digest(grade.s.PRED))

    def control(request):
        assert request == "same"
        return dict(before, primary=False)

    monkeypatch.setattr(v, "locked", control)
    result = grade.grade("same")
    assert not result["primary"]
    assert result["work"]["equal"] == 480 and result["work"]["interval"] == [0.0, 0.0]
    assert result["compact"]["views"] == result["masked"]
    assert result["compact"]["primary"]["robust"] == 158
    assert result["compact"]["primary"]["net"] == 139043403


def test_recorded_performance():
    if not v.SCORES.exists():
        pytest.skip("Needs both trained passes and the downstream physical comparison")
    observed = grade.d.read(v.SCORES, digest(v.SCORES))
    assert grade.d.encode(observed) == grade.d.encode(grade.grade(digest(v.REPORT)))
