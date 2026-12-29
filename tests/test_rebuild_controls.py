"""Paired whole-site intervals and a symmetric example selection rule."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_rebuild_results import tables

from atompile import rebuild_results as scores
from nanollm.workshop import drive_replay
from nanollm.workshop import rebuild as study


@pytest.fixture
def checks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rebuild_controls

    return rebuild_controls


class Fixed:
    def __init__(self, n):
        self.n = n

    def picks(self, name):
        k = 1 if name == "league" else 0
        return np.full((3 if name in scores.LEARNED else 1, self.n), k, dtype=int)


def test_distinct_leader_per_outcome(checks, monkeypatch):
    n = 8
    learner = np.array([[1.0] * n, [0.0] * n, [0.125, 0.25] * 4])
    fake = dict(
        league=learner,
        always_a=np.array([[0.4375] * n]),
        fixed=np.array([[1.0, 0.0, 0.0, 0.0] * 2]),
        neighbors=np.array([[0.0, 1.0, 0.0, 0.0] * 2]),
        feedback=np.zeros((1, n)),
    )
    monkeypatch.setattr(scores, "chosen_values", lambda a, b: fake)
    got = checks.comparison([{}] * n, None)
    assert got["percentiles"] == [0.625, 99.375]
    assert got["comparisons"] == 8 and got["draws"] == 8192
    assert got["score"]["leaders"] == ["always_a"]
    assert got["complete"]["leaders"] == ["fixed", "neighbors"]
    for outcome in ("score", "complete"):
        info = got[outcome]
        a = fake["league"] if outcome == "score" else (fake["league"] == 1.0).astype(float)
        v = info["difference"]
        assert v["mean"] == pytest.approx(info["league"] - info["best"])
        comparisons = []
        for k, r in info["controls"].items():
            b = fake[k][0] if outcome == "score" else (fake[k][0] == 1.0).astype(float)
            # Independently take site-averaged outcomes first.
            x = a.mean(axis=0) - b
            samples = x[scores.draw(n)].mean(axis=1)
            low, high = np.quantile(samples, [0.00625, 0.99375])
            assert [r["difference"][j] for j in ("mean", "low", "high")] == pytest.approx(
                [x.mean(), low, high]
            )
            comparisons.append((low, high))
            assert np.array_equal(np.array(r["won"]) + r["lost"] + r["tied"], [n] * 3)
        assert [v["low"], v["high"]] == pytest.approx(np.min(comparisons, axis=0))
    assert (
        got["score"]["difference"]["low"]
        < got["score"]["controls"]["always_a"]["difference"]["low"]
    )


def test_all_ties(checks):
    groups, _, _, _ = tables()
    rows = groups["test"]
    for row in rows:
        row["score"] = [0.25] * 7
    result = checks.comparison(rows, Fixed(len(rows)))
    for k in ("score", "complete"):
        assert result[k]["leaders"] == list(scores.game.METHODS)
        assert result[k]["difference"] == dict(mean=0.0, low=0.0, high=0.0)


def test_full_report_matches_primary_simple_pairs(checks):
    panels, _, _, records = tables()
    p = scores.read_decisions(panels["screen"], records)
    report = scores.report(panels, p)["panels"]["test"]
    got = checks.comparison(panels["test"], p)
    for name in scores.game.METHODS:
        r = report["differences"]["league-" + name]
        for k in ("score", "complete"):
            v = got[k]["controls"][name]["difference"]
            assert v["mean"] == r[k]["mean"]
            assert v["low"] <= r[k]["low"] <= r[k]["high"] <= v["high"]


def test_example_order_and_requests(checks, tmp_path):
    groups, _, _, _ = tables()
    rows = groups["test"]
    fixed = Fixed(len(rows))
    for row, (test, control) in zip(
        rows, [(0, 0), (0, 1), (0, 1), (1, 0), (1, 0), (1, 1)], strict=True
    ):
        row["passed"][0][-1] = control
        row["passed"][1][-1] = test
        row["score"] = scores.game.scores(row["passed"]).tolist()
    demo = checks.examples(rows, fixed, "always_a")
    assert demo["league_only"][7] == demo["control_only"][7] == 2
    assert demo["different_machines"] == 6
    assert [(r["reason"], r["index"]) for r in demo["examples"]] == [
        ("league_pass", 3),
        ("control_pass", 1),
    ]
    dest = tmp_path / "requests"
    checks.requests(dest, dict(replay=demo))
    assert len(list(dest.glob("*.json"))) == 4
    for example in demo["examples"]:
        i = example["index"]
        for j, role in enumerate(("rule", "league")):
            rec = json.loads((dest / f"{i:04d}-{role}.json").read_bytes())
            assert set(rec) == {"machine", "installation", "normalized"}
            site = study.sites()["test"][i]
            assert drive_replay.request(rec) == (study.menu(site)[j], site)
    with pytest.raises(FileExistsError):
        checks.requests(dest, dict(replay=demo))


def test_no_decisive_reverse_start(checks):
    groups, _, _, _ = tables()
    rows = groups["test"]
    fixed = Fixed(len(rows))
    for row in rows:
        row["passed"][1][-1] = row["passed"][0][-1]
    demo = checks.examples(rows, fixed, "fixed")
    assert [(q["reason"], q["index"]) for q in demo["examples"]] == [("different_machine", 0)]
    for row in rows:
        row["candidate"][1] = row["candidate"][0]
    with pytest.raises(ValueError, match="common physical"):
        checks.examples(rows, fixed, "fixed")
    for row in rows:
        row["passed"][1] = row["passed"][0].copy()
    same = checks.examples(rows, fixed, "fixed")
    assert same["different_machines"] == 0 and not same["examples"]


@pytest.mark.parametrize("which", ["speed", "torque"])
def test_trace_and_measurements(checks, tmp_path, which):
    from nanollm.workshop import two_archive

    test_id = "test.0000"
    site = study.sites()["test"][0]
    design = study.menu(site)[0]
    case = list(site.trials())[-1]
    spec = study.mode("test")
    steps, dt = two_archive.rows.speed_grid(case, spec)
    if which == "torque":
        dt = case["pitch_ps"] * 16 / steps
    result = dict(
        status="completed",
        steps=steps,
        requested_steps=steps,
        dt_ps=dt,
        admissible=True,
        failures=[],
        failed=[],
        credit=0.6,
        peak_reaction_nn=3.0,
        load_work_ev=13.0,
    )
    original = two_archive.measurement(test_id, 0, which, 3, design, case, spec, result)
    path = tmp_path / f"{which}-cold_reverse.npz"
    path.write_bytes(b"synthetic")
    item = dict(result=result, inspection=dict(file=path.name, sha256=checks.digest(path)))
    checks.reading(original, item, tmp_path)
    for field, value in (
        ("steps", steps - 1),
        ("peak_reaction_nn", 3.01),
        ("load_work_ev", 13.05),
        ("admissible", False),
        ("dt_ps", dt * 2),
    ):
        with pytest.raises(ValueError):
            checks.reading(original, dict(item, result={**result, field: value}), tmp_path)
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="trace"):
        checks.reading(original, item, tmp_path)
    result.update(
        status="unseated", steps=0, admissible=False, failures=["initial"], failed=["initial"]
    )
    other = two_archive.measurement(test_id, 0, which, 3, design, case, spec, result)
    with pytest.raises(ValueError, match="trajectory"):
        checks.reading(other, item, tmp_path)
    checks.reading(other, dict(item, inspection=None), tmp_path)


def test_incomplete_physical_log(checks, monkeypatch, tmp_path):
    groups, _, _, _ = tables()
    rows = groups["test"]
    demo = checks.examples(rows, Fixed(len(rows)), "fixed")
    proof = dict(replay=demo)
    monkeypatch.setattr(checks.shim_results, "rows", lambda *args: [])
    with pytest.raises(ValueError, match="Missing archived"):
        checks.replays(tmp_path, proof, None)
    first = demo["examples"][0]
    data = dict(
        id=first["id"], candidate=first["league"]["candidate"], drive="speed", case="warm_reverse"
    )
    monkeypatch.setattr(checks.shim_results, "rows", lambda *args: [data, data])
    with pytest.raises(ValueError, match="Duplicate"):
        checks.replays(tmp_path, proof, None)
