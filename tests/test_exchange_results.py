"""Matched drawings, exact legal means and decisions under shifted load directions."""

from pathlib import Path

import numpy as np
import pytest

from atompile import exchange_results as e


def inputs():
    all_parents = [
        dict(id="a", branch="fixed", seed=1),
        dict(id="b", branch="fixed", seed=2),
        dict(id="c", branch="fixed", seed=2),
        dict(id="d", branch="updated", seed=1),
    ]
    cases = [
        (q, dict(id=q["id"], pairs=[[0, 2], [1, 2], [1, 3]]))
        for q in (all_parents[0], all_parents[1], all_parents[3])
    ]
    gains = []
    for j in range(3):
        m = np.zeros((3, 16), dtype=np.int64)
        m[0, 8:] = 2000
        m[1, :8] = 2000 if j < 2 else -2000
        m[2, :] = e.t.FAILED
        gains.append(m)
    answers = {"controls": {k: [0] * 3 for k in e.t.CONTROLS}}
    attacks = {}
    for view in e.t.VIEWS:
        designs = {k: [0] * 3 for k in e.t.DESIGNERS}
        tests = {k: [0] * 3 for k in e.t.TESTERS}
        for seed in e.t.SEEDS:
            designs["league-" + str(seed)] = [1] * 3 if view == "original" else [0] * 3
        attacks[view] = {k: np.full((3, 8), 1 / 8) for k in tests}
        answers[view] = dict(designers=designs, testers=tests)
    return cases, gains, all_parents, answers, attacks


def test_means_and_weighting():
    result = e.report(*inputs())
    assert result["available"] == 3 and result["skipped"] == ["c"] and result["unresolved"] == 3
    p = result["primary"]
    assert p["mean"] == pytest.approx(1 / 6) and p["pass_change"] == pytest.approx(2 / 3)
    assert p["arm_balanced"] == 0.0 and p["all_parents"] == 0.125
    assert p["groups"]["updated.1"]["mean"] == -0.5
    assert (p["higher"], p["lower"], p["tied"]) == (2, 1, 0)
    normal = result["results"]["original"]["original"]
    rates = normal["controllers"]
    assert rates["uniform"]["pass_all"] == pytest.approx(2 / 9)
    assert rates["uniform"]["score"] == pytest.approx(-5 / 18)
    assert rates["uniform"]["failed"] == pytest.approx(1 / 3)
    assert rates["league"]["score"] == pytest.approx(1 / 6)
    assert rates["hindsight"]["pass_all"] == pytest.approx(2 / 3)
    assert rates["parent"]["score"] == 0 and rates["parent"]["pass_all"] == 0
    assert result["results"]["original"]["reverse"]["paired"]["league-supervised"]["mean"] == 0
    assert result["results"]["shifted"]["original"]["paired"]["league-supervised"]["mean"] == -0.5
    assert result["same"]["league-2731503"] == dict(same_pair=0, same_removal=0, same_fill=3)


def test_tester_and_unresolved():
    x = np.ones((3, 8), dtype=int) * 2000
    x[0, 0] = -2000
    x[1, :] = e.t.FAILED
    out = e.opposition(x, {"a": 0, "b": 1}, {"t": 0}, {"t": np.ones(8) / 8})["t"]
    assert out["a"].tolist() == [-0.5, -0.0625, -0.0625, -0.5, 1.0]
    assert out["b"].tolist() == [-1.0, -1.0, -1.0, -1.0, 1.0]
    with pytest.raises(ValueError):
        e.opposition(x, {"a": 0}, {"t": 1}, {"t": np.ones(8) / 8})
    with pytest.raises(ValueError):
        e.opposition(x, {"a": 0}, {"t": 0}, {"t": np.ones(8) / 2})


def test_grades_archive(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_exchange as g

    cases, y, *_ = inputs()
    raw = g.export(cases, y)
    samples = g.load(raw, cases)
    np.testing.assert_array_equal(np.stack(y), np.stack(samples))
    for bad in [raw + b" ", raw.replace(b'"a"', b'"b"'), raw.replace(b"2000", b"2e3"), b"[]"]:
        with pytest.raises(ValueError):
            g.load(bad, cases)


def test_public_grade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import grade_exchange as g

    if not g.REPORT.is_file():
        pytest.skip("Awaiting two sets of load responses")
    record = g.json.loads(g.REPORT.read_bytes())
    note, _, cases, q = g.players.locked(record["choices"])
    observed = g.load(g.archived(), cases)
    rebuilt = e.report(cases, observed, g.g.originals()["test"], note["answers"], q)
    assert all(record[key] == v for key, v in rebuilt.items())
    assert record["observations"] == g.j.digest(g.j.REPORTS["test"])
    assert record["scoring"] == g.j.digest(g.Path(e.__file__))
