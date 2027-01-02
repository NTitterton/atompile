"""Check off-diagonal transfer, unreachable launches and resampling by drawing."""

from __future__ import annotations

import numpy as np
import pytest

from atompile import cross_inspection as m
from atompile.fetch import digest


@pytest.fixture(scope="module")
def questions():
    doc = m.settings()
    return m.s.fresh(doc["sources"][str(m.s.PLAN)])


def sample():
    z = np.zeros((m.N, 16, 16), np.int64)
    x = {role: {} for role in m.p.ROLES}
    for i, family in enumerate(m.FAMILIES):
        x["designer"][family + "-league"] = np.full(m.N, i, np.int64)
        for key, j in (("fixed", 8), ("supervised", 9), ("league", i)):
            x["inspector"][family + "-" + key] = np.full(m.N, j, np.int64)
    return z, z.copy(), x


def test_same_family_gain_cannot_change_crossing(questions):
    games, hits, x = sample()
    # Each self-play inspector finds a loss against its own designer only.
    hits[:, :, :3] = 8
    games[:, :, :3] = m.UNIT
    for i in range(3):
        games[:, i, i] = 0
    panel, deltas = m.table(games, hits, x)
    assert panel["impossible"] == m.N * 13
    assert panel["same_family"]["pooled"]["compared"]["mean"] == 1
    assert panel["crossed"]["pooled"]["compared"]["equal"] == 480
    row = panel["matrix"]["mixed-league"]
    assert row["uniform"]["mean"] == 1 / 16 and row["best"]["mean"] == 1
    assert row["inspectors"]["mixed-fixed"]["impossible"] == 480
    assert row["inspectors"]["mixed-league"]["optimal_positive"] == 480
    assert row["inspectors"]["separate-league"]["positive"] == 0
    assert not m.interval(questions, deltas)["benefit"]
    assert (deltas == 0).all()


def test_pooled_transfer_sign_and_pairing(questions):
    games, hits, x = sample()
    hits[:, :, :3] = 8
    games[:, 0, 0] = m.UNIT
    games[:, 1, 1] = m.UNIT // 2
    games[:, 2, 2] = m.UNIT // 4
    panel, deltas = m.table(games, hits, x)
    assert panel["same_family"]["pooled"]["compared"]["mean"] == 0
    assert np.array_equal(deltas[:, 0], m.UNIT * np.array([1, 1, 0.5, 0.5, 0.25, 0.25]))
    positive = m.interval(questions, deltas)
    assert positive["benefit"] and positive["interval"] == [3.5 / 6] * 2
    assert positive["higher"] == 480 and positive["net"] == 3_500_000 * 8 * 480
    assert not m.interval(questions, -deltas)["benefit"]
    # Two large and opposite contributions always cancel within the drawing.
    opposite = np.zeros_like(deltas)
    opposite[0, ::3] = m.UNIT
    opposite[1] = -opposite[0]
    assert m.interval(questions, opposite)["interval"] == [0, 0]
    opposite[2, 0] = m.UNIT
    rare = m.interval(questions, opposite)
    assert rare["mean"] > 0 and rare["interval"][0] == 0 and not rare["benefit"]
    with pytest.raises(ValueError):
        m.interval(questions[::-1], deltas)
    with pytest.raises(ValueError):
        m.interval(questions, deltas[:5])
    with pytest.raises(ValueError):
        m.interval(questions, deltas.astype(float))


def test_changing_the_designer_changes_the_best_response():
    games, hits, x = sample()
    hits[:, :, :2] = 8
    games[:, :, :2] = m.UNIT
    games[:, 0, 1] = 0
    games[:, 1, 0] = 0
    games[:, 2, :2] = m.UNIT
    z, _ = m.table(games, hits, x)
    assert z["matrix"]["original-league"]["inspectors"]["mixed-league"]["mean"] == 1
    assert z["matrix"]["mixed-league"]["inspectors"]["mixed-league"]["mean"] == 0
    assert z["matrix"]["separate-league"]["best"]["positive"] == 0
    # A zero-work pass is still a pass.
    hits[0, 1, 15] = 1
    z, _ = m.table(games, hits, x)
    assert z["impossible"] == m.N * 14 - 1
    games[0, 1, 15] = m.d.SCALE + 1
    with pytest.raises(ValueError):
        m.table(games, hits, x)
    games[0, 1, 15] = 0
    x["inspector"]["mixed-league"][-1] = 16
    with pytest.raises(ValueError):
        m.table(games, hits, x)


def test_combines_both_frozen_bases_and_training_controls(questions):
    old = {v: {r: {k: [0] * 480 for k in m.prior.voting.TEAMS} for r in m.p.ROLES} for v in m.VIEWS}
    new = {
        v: {r: {k: [1] * 480 for k in m.study.voting.TEAMS} for r in m.p.ROLES} for v in m.s.VIEWS
    }
    cfg = m.s.original.settings()["sources"]
    model = m.d.read(m.p.TASKS, cfg[str(m.p.TASKS)])["model"]
    games, hits, _ = sample()
    hits[:, :, 1] = 8
    games[:, 0, 1] = m.UNIT
    out = m.compare(questions, old, new, games, hits, model)
    assert out["primary"]["equal"] == 480
    assert out["primary"]["sha256"] == m.hashlib.sha256(bytes(m.DRAWS * 8)).hexdigest()
    for v in m.VIEWS:
        t = out["views"][v]
        assert len(t["matrix"]) == 13
        assert all(len(g["inspectors"]) == 11 for g in t["matrix"].values())
        assert t["matrix"]["separate-base"]["inspectors"]["separate-base"]["mean"] == 1
        assert t["matrix"]["separate-base"]["inspectors"]["base"]["mean"] == 0
        assert len(t["crossed"]["rows"]) == 6
    new["shuffled"]["inspector"]["league"][0] = True
    with pytest.raises(ValueError):
        m.vectors(old, new, model, questions)


def test_published_scores():
    if not m.RESULT.exists():
        pytest.skip("Awaiting both sets of committed choices and the shared launches")
    report = m.d.read(m.RESULT, digest(m.RESULT))
    assert m.d.encode(report) == m.d.encode(m.grade(digest(m.s.PRED), digest(m.s.GEARS)))
    for view in m.VIEWS:
        data = report["views"][view]["matrix"]
        for k in ("original-league", "mixed-league", "separate-league"):
            direct = m.d.read(
                m.s.RESULT if k.startswith("separate-") else m.s.original.RESULT,
                digest(m.s.RESULT if k.startswith("separate-") else m.s.original.RESULT),
            )
            role = "league" if k.startswith("separate-") else k
            assert data[k]["inspectors"][k]["total"] == direct["views"][view][role]["team_total"]
