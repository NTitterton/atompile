"""Compare a fixed set of unresolved drawings with one passing positive control."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import reinforce_guard

    return reinforce_guard


def test_original(driver):
    cfg, _, first, prior = driver.inputs()
    select = driver.selected(prior)
    assert len(select) == 11 and prior["lightest"] in select
    assert all(
        (k in select) == (v["status"] == "unresolved" or k == prior["lightest"])
        for k, v in prior["drawings"].items()
    )
    stops = 0
    for k in select:
        item = first["trials"][k]
        data = driver.comparison(cfg, item, item, prior["drawings"][k])
        assert all(data["same_states"])
        if item["failure"]:
            assert data["judgment"]["status"] == "unresolved"
            stops += 1
    assert stops == 2
    assert driver.ag.LIMIT_MDEG == 1500


def test_guard_does_not_change_deflection(driver):
    cfg, _, first, prior = driver.inputs()
    best = prior["lightest"]
    old = first["trials"][best]
    trial = deepcopy(old)
    for r in trial["readings"]:
        r["angle_mdeg"] += 600
    record = driver.comparison(cfg, trial, old, prior["drawings"][best])
    assert record["old_limit_on_new_rows"] == "unresolved"
    assert record["judgment"]["status"] == "passed"
    trial["readings"][0]["angle_mdeg"] = 1500
    assert (
        driver.comparison(cfg, trial, old, prior["drawings"][best])["judgment"]["status"]
        == "unresolved"
    )
    trial["failure"] = "unknown"
    with pytest.raises(ValueError):
        driver.comparison(cfg, trial, old, prior["drawings"][best])


def test_observed(driver):
    if not driver.OUT.is_file():
        pytest.skip("Diagnostic pending")
    assert (
        driver.first.r.c.encode(driver.run(SimpleNamespace(check=True))) == driver.OUT.read_bytes()
    )


def test_restore_mass_order(driver):
    frames = {"a": [2, 4], "b": [1, 5]}
    ordered = driver.ordered(frames, ["b", "a"])
    assert list(ordered) == ["b", "a"] and ordered == frames
    for bad in (["b"], ["b", "a", "a"], ["b", "x"]):
        with pytest.raises(ValueError, match="inventory"):
            driver.ordered(frames, bad)


def test_record_identity(driver):
    if not driver.OUT.exists():
        pytest.skip("Waiting for the stored calculation")
    raw = driver.first.r.read(driver.OUT)
    if driver.digest(driver.OUT) == driver.ARCHIVED:
        assert raw["runner"] == driver.MEASURED_WITH
    else:
        assert raw["runner"] == driver.digest(Path(driver.__file__))
