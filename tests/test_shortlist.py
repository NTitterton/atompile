"""Protect candidate counts, input provenance and the portable short-screen replay."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("shortlist")


def test_salted_draw(study):
    spec = study.panel.read(study.CFG)["test"]
    moves = list(study.MENU[:5])
    a = study.pools("a" * 64, moves, spec)
    b = study.pools("b" * 64, moves, spec)
    assert a["v1"] == moves and a["all"] == list(study.MENU)
    assert len(set(a["uniform"])) == 5 and a["uniform"] != b["uniform"]
    assert study.pools("a" * 64, moves[::-1], spec)["uniform"] == a["uniform"]
    for bad in [moves[:-1], moves + ["120"], moves[:-1] + [moves[0]], moves[:-1] + ["900"]]:
        with pytest.raises(ValueError, match="different valid placements"):
            study.pools("a" * 64, bad, spec)


def test_shortlist_replay(study):
    data = study.recover(Path("reports"))
    assert (
        study.fingerprint(data)
        == "d602b3b25b395d6481aaf3066511410e72dd1c024eaaba6e4555730f51d82f0a"
    )
    assert len(data["requests"]) == 96
    assert len(study.metrics.groups(data)) == 24
    assert data["short"]["v1.available"] == 16
    assert data["short"]["all.available"] == 20
    assert data["short"]["uniform.available"] == 13
    jobs, assignments = study.schedule(data, study.trials.virtual_grids())
    assert len(jobs) == 4366
    assert len(assignments) == 1107
    for r in data["requests"]:
        assert r["moves"] == [r["choices"][f"v1.rank{i}"] for i in range(1, 6)]
        for code in set(r["choices"].values()):
            items = assignments[r["id"], code]
            assert set(items.values()) <= jobs.keys()
            expected = (*study.trials.CASES, "half_step") if r["slot"] == 0 else study.trials.CASES
            assert tuple(items) == expected


def test_five_placement_bound_is_one_code_for_four_cases(study):
    analysis = importlib.import_module("shortlist_results")
    spec = study.panel.read(study.CFG)["test"]
    group = {"v1": "abcde", "uniform": "fghij", "all": "abcdefghij"}
    choices = {
        f"{p}.rank{i}": c for p, v in group.items() if p != "all" for i, c in enumerate(v, 1)
    }
    choices.update(
        {f"{p}.{k}": v[i] for p, v in group.items() for i, k in enumerate(spec["rules"])}
    )
    q = dict(id="example", slot=0, brief=dict(mesh="H16-S16", load=810, pitch=18), choices=choices)
    panels = {}
    for c in group["all"]:
        grades = [0.8, 0.8, 0, 0] if c == "a" else [0, 0, 0.9, 0.9] if c == "c" else [0, 0, 0, 0]
        panels[q["id"], c] = {
            k: dict(
                token=k + c,
                delivery=v,
                admissible=v > 0,
                accurate=True,
                status="completed",
                failed=[] if v else ["ratio"],
            )
            for k, v in zip([*analysis.CASES, "half_step"], [*grades, 0], strict=True)
        }
    spec = dict(spec, take=1, cells=1)
    data = dict(requests=[q], settings=dict(test=spec))
    res = analysis.results(data, panels)
    scores = res["summary"]
    assert res["primary"]["overall"]["difference"] == pytest.approx(0.05)
    assert res["primary"]["percentiles"] == pytest.approx([0.05, 0.05])
    assert scores["v1.ceiling"]["overall"]["delivery"] == pytest.approx(0.45)
    assert scores["uniform.ceiling"]["overall"]["delivery"] == 0
    assert scores["all.learned"]["short_per_request"] == 2700
    assert scores["v1.learned"]["short_per_request"] == 180
    assert scores["v1.first"]["short_per_request"] == 0
    assert scores["v1.first"]["changed"] == 1
    assert len(list(analysis.grade_rows(data, panels))) == 50
    choices["v1.learned"] = "z"
    with pytest.raises(ValueError, match="outside"):
        analysis.select(q, panels, spec)
