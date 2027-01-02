"""Check reversal and regret in physical coordinates."""

import hashlib

import numpy as np
import pytest

from atompile import marker_scores as x
from atompile.fetch import digest


def prompts():
    return [x.d.pattern(str(i) * 16, k) for k in x.d.PAIRS for i in range(4)]


def test_position_identity():
    a = [0] * 480
    b = [0, 15, 3, 3] * 120
    s, gap = x.retention(a, b, "cuts", "designer")
    assert s["same"] == s["marker"] == 120
    assert s["neither"] == 240 and s["mean"] == 0
    assert gap.tolist() == [1, -1, 0, 0] * 120
    for role, order in (("designer", "openings"), ("inspector", "cuts"), ("designer", "average")):
        score, change = x.retention(a, b, order, role)
        assert change is None and "marker" not in score and score["changed"] == 360
    with pytest.raises(ValueError):
        x.retention(a, b[:-1] + [True], "both", "inspector")


def test_signed_resampling():
    seq = np.asarray([1, -1, 0, 0] * 120, np.int64)
    result = x.sensitivity(prompts(), seq)
    assert result["finding"] == "unresolved"
    groups = np.random.default_rng(270102301)
    values = []
    for _ in range(100):
        draw = groups.integers(0, 4, (200, 480))
        values.extend(((draw == 0).sum(1) - (draw == 1).sum(1)).tolist())
    assert hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest() == result["sha256"]
    values.sort()
    assert result["limits"] == [values[499], values[19500]]
    assert x.sensitivity(prompts(), np.ones_like(seq))["finding"] == "physical"
    assert x.sensitivity(prompts(), -np.ones_like(seq))["finding"] == "position"
    with pytest.raises(ValueError):
        x.sensitivity(prompts(), seq + 1)
    with pytest.raises(ValueError):
        x.sensitivity(prompts()[:-1] + prompts()[:1], seq)


def test_table_values():
    table = np.zeros((480, 16, 16), np.int64)
    table[:, 3, 4] = 800
    table[:, 4, 4] = 400
    table[:, 5, 3] = 200
    coverage = np.full((480, 16), 70, np.int64)
    coverage[:, 4] = 30
    row = x.performance([4] * 480, [4] * 480, table, coverage)
    assert row["credit"] == 400 * 480 and row["optimal"] == 0
    assert row["robust"] == 30 * 480 and row["team_total"] == 400 * 480
    assert row["uniform_total"] == 480 * (16 * 800 - 1200)
    assert row["team_regret"] == 0.00005
    assert x.performance([3] * 480, [4] * 480, table, coverage)["optimal"] == 480
    answers = {
        name: {
            role: {k: [4 if role == "inspector" else 3] * 480 for k in x.m.TEAMS}
            for role in x.p.ROLES
        }
        for name in x.ORDERS
    }
    answers["cuts"]["designer"]["league"] = [12] * 480
    report = x.compare(prompts(), answers, table, coverage)
    assert (
        report["primary"]["mean"] == -1 and report["primary"]["resampling"]["finding"] == "position"
    )
    assert report["payoffs"]["cuts"]["league"]["team_total"] == 480 * 800
    del answers["both"]["designer"]["base"]
    with pytest.raises(ValueError):
        x.compare(prompts(), answers, table, coverage)
    coverage[0, 3] = 0
    with pytest.raises(ValueError):
        x.performance([4] * 480, [4] * 480, table, coverage)


def test_registration():
    if not x.REPORT.exists():
        pytest.skip("Presentation comparison pending")
    record = x.d.read(x.REPORT, digest(x.REPORT))
    assert record == x.grade(record["predictions"], record["original"])
    items = record["primary"]
    assert items["same"] + items["marker"] + items["neither"] == 480
