"""Read the portable approximation, preserving first choices and false alarms."""

import json
from pathlib import Path

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.gears import fast_estimates as fe
from nanollm.gears import turn_exam as exam

GRID = Path("examples/drive/fast-turns.parquet")
KEY = "92311f52a9cbe701d62351b1c5653521a37cb94b0d6bcfd6b0d2373c22e66d77"


@pytest.fixture(scope="module")
def grid():
    return fe.Estimates.load(GRID, sha256=KEY)


def test_all_choices_recover_estimate_table(grid):
    file = Path("reports/fast-turns.json")
    receipt = json.loads(file.read_bytes())
    assert receipt["sha256"] == KEY
    assert receipt["cases"] == 151800
    assert receipt["clipped"] == 264
    doc = json.loads(Path("reports/fast-inputs.json").read_bytes())
    assert doc["estimates"] == digest(file)
    prompts = exam.questions()
    q = [fe.encoding.parse(row["prompt"]) for row in prompts]
    selections = grid.choose(q)
    assert {r["id"]: fe.ta.CODES[v] for r, v in zip(prompts, selections, strict=True)} == doc[
        "interpolated"
    ]["test"]
    p, y = grid.predict(q)
    assert p.shape == y.shape == (960, 75, 4)
    assert not y[~p].any() and p.sum((0, 1)).tolist() == doc["roles"]["test"]["estimated_passes"]
    idx = fe.indices(q)
    assert np.unique(idx).size == 43665
    assert not grid.data.flags.writeable
    with pytest.raises(ValueError, match="centroid|each action"):
        grid.inputs(q[:2], centroid=True)
    with pytest.raises(ValueError, match="Different"):
        fe.Estimates.load(GRID, sha256="a" * 64)


def test_independent_stress_grades(grid, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import turn_labels

    z = grid.data.reshape(-1, 9)
    values = {k: v for k, v in zip(fe.VALUES, z[:, 1:].T, strict=True)}
    values["state"] = (z[:, 0] != 3).astype(int)
    for limit in (5, 9, 13, 20, 40):
        passed = fe.passed(z, limit)
        assert np.array_equal(turn_labels.gates(values, limit), passed)
        inputs = fe.features(z, limit)
        assert inputs.shape == (151800, 15)
        assert np.abs(inputs).max() <= 2
        assert (inputs[:, :4].sum(1) == 1).all()
        assert np.array_equal(inputs[:, -2], passed)
        assert np.array_equal(inputs[:, -1], (z[:, 8] * passed).astype(np.float32))
    for bad in [(0, 8), (5, 6), (1, 7)]:
        corrupt = grid.data.copy()
        corrupt.reshape(-1, 9)[bad] = -1
        with pytest.raises(ValueError):
            fe.Estimates(corrupt)


def test_does_not_hide_approximation_errors(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import fast_errors as ae

    p = np.array([True, True, False, False])
    a = np.array([True, False, True, False])
    x = np.array([0.5, 0.8, 0, 0])
    y = np.array([0.9, 0, 0.7, 0])
    r = ae.errors(p, x, a, y)
    assert r["both_passed"] == r["both_failed"] == r["false_pass"] == r["false_rejection"] == 1
    assert r["mae"] == pytest.approx(0.475)
    assert r["on_common_passes"]["mae"] == pytest.approx(0.4)
    assert r["bias"] == pytest.approx(-0.075)
    assert sum(r["contributions"].values()) == pytest.approx(-0.075)
    with pytest.raises(ValueError):
        ae.errors(p, x + 0.01, a, y)
    assert ae.errors(~p, 0 * x, p, x)["on_common_passes"]["mae"] is None


def test_command_separates_ranking_and_a_direct_pass(grid, monkeypatch, capsys, mount_cad):
    import argparse

    from nanollm.gears import fast_command as command
    from nanollm.gears import turn_live

    assert command.PIN == KEY
    assert digest(command.TABLE) == KEY
    monkeypatch.setattr(command, "grid", lambda method: grid)
    p = argparse.ArgumentParser()
    exam.configure(p)
    brief = Path("examples/briefs/cycle-placement.json")
    exam.run(p.parse_args(["estimate", "--request", str(brief), "--top", "75", "--json"]))
    out = json.loads(capsys.readouterr().out)
    assert out["any_credit"] == 12 and out["all_pass"] == 0
    assert out["ranked"][0]["code"] == "212"
    assert out["ranked"][0]["estimated_passes"] == 1
    assert {r["code"] for r in out["ranked"]} == set(fe.ta.CODES)
    b = turn_live.request(brief.read_bytes())
    mount_cad(b)
    for row in out["ranked"]:
        trial = row["trials"]
        assert list(trial) == list(fe.ta.CASES)
        assert row["estimated_passes"] == sum(not t["failed"] for t in trial.values())
        assert row["estimated_delivery"] == pytest.approx(
            sum(t["credit"] for t in trial.values()) / 4
        )
        if row["code"] == "212":
            assert trial["nominal"]["failed"] == ["collision"]
            assert trial["near"]["failed"] == ["support"]
        pose = b.physical(row["code"])
        for key in ("span_angstrom", "axial_angstrom", "clock"):
            assert row[key] == pose[key]
    committed = turn_live.commit(b, None, "interpolated", None)
    assert committed["code"] == "212" and committed["estimates"] == KEY
    exam.run(p.parse_args(["estimate", "--index", "247", "--top", "1"]))
    assert "All estimates score zero" in capsys.readouterr().out
    for opt in [["--top", "0"], ["--code", "2222"], ["--index", "961"]]:
        with pytest.raises(ValueError):
            exam.run(p.parse_args(["estimate", *opt]))
    with pytest.raises(ValueError, match="separate full-menu"):
        exam.run(p.parse_args(["choose", "never.json", "--policy", "interpolated", "--disjoint"]))


def test_matching_reaction_report():
    folder = Path("reports")
    r = json.loads((folder / "fast-reactions.json").read_bytes())
    a = json.loads((folder / "fast-cycle-play.json").read_bytes())
    assert r["approximate"] == digest(folder / "fast-turns.json") == a["estimates"]
    assert a["script"] == r["error"] == digest(Path("scripts/fast_errors.py"))
    assert r["code"] == digest(Path("scripts/fast_reactions.py"))
    assert a["settings"] == r["motions"] == 27724
    assert r["total"]["coarse"] == a["all"]["total"]
    for k, t in r["mesh"].items():
        assert t["coarse"] == a["meshes"][k]["total"]
        assert t["support"]["at_peak"] == t["failures_on_actual_passes"]["support"]
        assert t["support"]["cad_under_limit"] <= t["support"]["at_peak"]
        assert t["n_changed"] <= t["trials"]
    assert sum(b["support"]["at_peak"] for b in r["case"].values()) == 15040
