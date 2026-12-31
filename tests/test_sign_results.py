"""Grade fabricated panels in memory. Never consult fresh force files by default."""

from copy import deepcopy

import numpy as np
import pytest

from atompile import sign_results as s
from atompile.fetch import digest

p = s.p


def test_metrics_and_bins():
    y = np.array([[0, 0, 0, 1, 1, 1]])
    f = np.array([[0.0, 0.1, 0.8, 0.4, 0.95, 1.0]])
    t = s.metrics(y, f)
    assert t["passes"] == 3 and t["class_errors"] == 2
    assert abs(t["brier"] - (0.1**2 + 0.8**2 + 0.6**2 + 0.05**2) / 6) < 1e-14
    bins = s.bins(y, f)
    assert bins["9"]["n"] == 2 and bins["0"]["n"] == 1
    with pytest.raises(ValueError):
        s.metrics(y, f - 0.1)
    with pytest.raises(ValueError):
        s.metrics(y, np.array([0.6]))


def test_inspector_advantage():
    y = np.zeros((12, 8))
    f = np.zeros_like(y)
    f[:, 3] = 1
    a = s.payoff(y, f, {"perfect": f, "even": np.full_like(y, 0.125)})
    assert a["uniform"] == 0.125 and a["oracle"] == 1
    assert a["players"]["even"]["mixture"] == a["uniform"]
    assert a["players"]["perfect"]["mixture"] == 0.5625
    with pytest.raises(ValueError):
        s.payoff(y, f, {"bad": 2 * f})


def test_shortlist_priority():
    cases = [dict(name=q) for q in ("g", "e", "c", "a", "b", "d")]
    u = s.opening(cases, list(range(6)), np.array([1, 2, 3, 4, 3, 4]), np.array([8, 1, 4, 1, 8, 3]))
    assert u == dict(names=["a", "d", "b", "c"], counts=[1, 3, 8, 4], one=1, four=8, complete=1)


def test_synthetic_forecast_panel():
    board = p.build()
    cases = board["evaluation"]
    rng = np.random.default_rng(173)
    y = rng.integers(0, 2, (196, 8))
    peak = np.array([max(q["inputs"]["estimate_udeg"]) / 1000 for q in cases])
    raw = {
        str(i): s.c.pack(
            {k: rng.normal(size=(n, 16)).astype(np.float32) for k in s.c.order(False)}, i
        )
        for i, n in enumerate(s.c.CONTEXTS)
    }
    result = s.evaluate(board, raw, y, peak)
    assert result["names"] == [q["name"] for q in cases]
    assert result["players"]["league"]["n"] == 1568
    assert len(result["players"]) == 17
    assert all(t["n"] == 196 for t in result["players"]["logistic"]["signs"].values())
    assert len(result["inspectors"]["players"]) == 12
    assert len(result["mass"]["four"]["shortlists"]) == 19
    assert abs(np.mean(result["difference"]) - result["primary"]) < 1e-15
    assert result["improved"] + result["worse"] == 196
    assert len(p.encode(result)) < 500000


def test_membership_is_locked():
    cases = p.build()["evaluation"]
    old = p.read("four-cuts")["results"]
    # Construct a full synthetic all-pass panel, distinct from any force records.
    record = dict(new=[q["name"] for q in cases], reused=sorted(old), results=deepcopy(old))
    for r in cases:
        u = r["inputs"]
        row = dict(
            mass_mDa=u["mass_mDa"], nominal_pN_nm=1070, successes=8, passed=True, directions={}
        )
        for k, v in zip(p.LABELS, u["estimate_udeg"], strict=True):
            row["directions"][k] = dict(
                estimate_mdeg=v / 1000,
                load=1070 if k.endswith("+") else -1070,
                passed=True,
                status="resolved",
                returns=True,
                valid=True,
                along_mdeg=30.0,
            )
        record["results"][r["name"]] = row
    y, _ = s.targets(cases, record)
    assert y.sum() == 1568
    first = record["results"][record["new"][0]]
    first["directions"]["04+"]["load"] = -1070
    with pytest.raises(ValueError):
        s.targets(cases, record)
    record["new"][1] = record["new"][0]
    with pytest.raises(ValueError):
        s.targets(cases, record)


@pytest.mark.skipif(not p.REPORT.exists(), reason="Collect signed predictions before grading")
def test_published_result():
    doc = s.report(digest(p.PLAN), digest(p.PRED), digest(s.MEASURED))
    assert p.encode(doc) == p.REPORT.read_bytes()
