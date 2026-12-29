"""Post hoc Five Loads summaries preserve ties, failures and both measurements."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import compare_loads

    return compare_loads


def row(tooth, left, right):
    def measurement(x):
        return dict(ok=x is not None, mean_torque_pN_nm=x, supply_eV=70, power_nW=12)

    return dict(
        tooth=tooth, start="cold_forward", coarse=measurement(left), fine=measurement(right)
    )


def test_groups(study):
    data = [row(0, 10, 8), row(1, 10, 11), row(2, None, None), row(3, 5, None), row(4, None, 7)]
    assert study.summarize(data) == dict(
        starts=5,
        both=2,
        coarse_only=1,
        fine_only=1,
        neither=1,
        median_absolute_change_pN_nm=1.5,
        max_absolute_change_pN_nm=2,
    )
    assert study.summarize(data[2:])["median_absolute_change_pN_nm"] is None
    assert study.floors(data[:2], 2)["both"] == 8
    assert study.floors(data[:2][::-1], 2)["coarse"]["tooth"] == 0
    assert study.floors(data[0:1] + data[-1:], 2)["both"] is None
    with pytest.raises(ValueError):
        study.floors(data * 2, 10)
    with pytest.raises(ValueError):
        study.floors(data, 32)
    with pytest.raises(ValueError):
        study.summarize([])


def test_observed(study):
    if not study.OUT.exists():
        pytest.skip("Comparison pending")
    report = study.analyze()
    assert report == json.loads(study.OUT.read_text())
    for panels in report["budgets"].values():
        for case in panels.values():
            for axis in (case["by_start"].values(), [d["starts"] for d in case["by_load"]]):
                for k in ("both", "neither", "coarse_only", "fine_only", "starts"):
                    assert sum(d[k] for d in axis) == case["starts"][k]


def test_middle_setting(study):
    if not study.OUT.exists():
        pytest.skip("Comparison pending")
    raw = study.archive.compressed(study.archive.RAW, 30_000_000)
    cases = set()
    for row in raw["measurements"]:
        panel, body, i, tooth, drive, label = row["key"]
        if body in ("intact", "reference") or drive != "speed" or row["result"]["admissible"]:
            continue
        assert (i, tooth, label) == (2, 0, "cold_reverse")
        assert row["result"]["failed"] == ["clearance"]
        cases.add((body, panel))
    assert cases == {
        (body, panel)
        for body in study.archive.api.BODIES[2:]
        if body != "spring-ring"
        for panel in ("5fs", "1.25fs")
    }
