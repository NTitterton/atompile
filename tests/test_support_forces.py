"""All four restorations must face the same eight loads on the first four drafts."""

import json
from pathlib import Path

import pytest

from atompile import support_forces as z

p, g = z.p, z.study.g


def data():
    panel = []
    rows = []
    for i in range(8):
        row = dict(
            id=f"test-{i // 2:03d}-{i % 2}", removed=[0, 1, 2, i + 3, 15], menu=[30, 17, 1, 31]
        )
        panel.append(row)
        for j in row["menu"]:
            a = row["removed"] + [j]
            rows.append(dict(paths=a, status="eligible", carbon_sha256=p.stamp(a)))
    jobs = z.selection(panel, rows)
    votes = dict(
        order=[q["id"] for q in panel],
        restoration={k: [17] * 8 for k in g.DESIGN},
        diameter={k: [[0] * 4 for _ in panel] for k in g.CHALLENGE},
    )
    votes["restoration"]["gain"] = [30] * 8
    votes["diameter"]["native"] = [[1] * 4 for _ in panel]
    drawings = {
        k: dict(paths=r["paths"], carbon_sha256=r["carbon_sha256"], mass_mDa=p.inventory.MASS)
        for k, r in jobs.items()
    }
    results = {}
    for name, job in jobs.items():
        success = job["option"] == 1
        steps = {
            pair + s: dict(passed=success or pair + s != "04-", returns=True, valid=True)
            for pair in p.AXES
            for s in ("+", "-")
        }
        results[name] = dict(
            mass_mDa=p.inventory.MASS,
            nominal_pN_nm=1070,
            passed=success,
            successes=7 + int(success),
            valid=8,
            returned=8,
            margin_mdeg=0.5 if success else -0.5,
            directions=steps,
        )
    return rows, panel, votes, jobs, drawings, results


def test_panel():
    rows, panel, votes, jobs, drawings, results = data()
    assert len(jobs) == 16
    assert jobs == z.selection(panel, list(reversed(rows)))
    out = z.grade(panel, votes, jobs, drawings, results)
    assert out["totals"] == dict(
        drawings=16, all_eight=4, signed=128, passed=116, returned=128, valid=128
    )
    assert out["available"] == 4 and out["failures"] == 12
    assert out["repair"]["gain"]["all_eight"] == 0
    assert out["repair"]["league"]["all_eight"] == 4
    assert out["challenge"]["league"]["revealed"] == 12
    assert out["challenge"]["native"]["revealed"] == 0
    assert set(out["qualifying"]) == set(out["repair"]["league"]["wheels"])


@pytest.mark.parametrize("issue", ["layout", "status", "menu", "not_unique", "few"])
def test_panel_eligibility(issue):
    rows, test, *_ = data()
    if issue == "layout":
        test[0], test[1] = test[1], test[0]
    if issue == "status":
        rows[2]["status"] = "imbalance"
    if issue == "menu":
        test[2]["menu"].reverse()
    if issue == "not_unique":
        rows[1]["carbon_sha256"] = rows[2]["carbon_sha256"]
    if issue == "few":
        test = test[:3]
    with pytest.raises(ValueError):
        z.selection(test, rows)


@pytest.mark.parametrize(
    "issue",
    ["mass", "hash", "option", "count", "test", "direction", "release", "load", "limit", "method"],
)
def test_integrity(issue):
    _, panel, votes, jobs, drawings, results = data()
    key = next(iter(jobs))
    if issue == "mass":
        drawings[key]["mass_mDa"] += 1
    if issue == "hash":
        drawings[key]["carbon_sha256"] = "x"
    if issue == "option":
        jobs[key]["option"] = 1
    if issue == "count":
        results[key]["valid"] -= 1
    if issue == "test":
        panel.reverse()
    if issue == "direction":
        votes["diameter"]["league"][0][0] = 4
    if issue == "release":
        results[key]["directions"]["04+"]["returns"] = False
    if issue == "load":
        del results[key]
    if issue == "limit":
        results[key]["nominal_pN_nm"] = 1000
    if issue == "method":
        del votes["restoration"]["gain"]
    with pytest.raises(ValueError):
        z.grade(panel, votes, jobs, drawings, results)


@pytest.mark.skipif(
    not Path("reports/support-forces.json").exists(), reason="Await nominal force trials"
)
def test_published():
    record = json.loads(Path("reports/support-forces.json").read_bytes())
    board, votes = g.verify(record["questions"], record["choices"])
    assert (
        z.grade(board["test"], votes, record["jobs"], record["drawings"], record["results"])
        == record["decision"]
    )
    assert record["decision"]["totals"]["signed"] == 128
