"""Check registered geometry controls, all-or-none torque grades and failures."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from scripts.workshop import tested_torque as runner

t = runner.study


def test_registered_schedule(tmp_path):
    cfg = t.plan()
    assert t.GRID == (1000, 1040, 1045, 1050, 1055, 1060, 1065, 1070)
    assert len(t.jobs()) == 40 and len(t.steps.TAGS) == 8
    assert cfg["mass_mDa"] == 121998151
    assert cfg["arms"]["shifted"] == cfg["arms"]["original"]
    assert all(runner.digest(Path(k)) == v for k, v in cfg["sources"].items())
    different = tmp_path / "plan.json"
    different.write_bytes(t.CONFIG.read_bytes() + b" ")
    with pytest.raises(ValueError):
        t.plan(different)


def test_levels_and_ties():
    levels = {arm: {p: dict(passes=7) for p in t.GRID} for arm in t.ARMS}
    assert t.decision(levels)["primary"] == "tie"
    levels["spring"][1050]["passes"] = 8
    assert t.decision(levels)["primary"] == "lower"
    levels["shared"][1050]["passes"] = 8
    assert t.decision(levels)["primary"] == "tie"
    levels["shared"][1065]["passes"] = 8
    levels["shifted"][1070]["passes"] = 8
    x = t.decision(levels)
    assert x["primary"] == "higher"
    assert x["accepted_pN_nm"]["shared"] == [1050, 1065]
    assert x["shared_minus_spring_pN_nm"] == 15
    assert x["shifted_vs_original"] == "higher"
    del levels["loss"][1040]
    with pytest.raises(ValueError):
        t.decision(levels)


def test_band_is_inclusive_and_returns_matter():
    rows = {
        tag: dict(
            passed=True, status="resolved", along_mdeg=20 if tag.endswith("+") else 40, returns=True
        )
        for tag in t.steps.TAGS
    }
    assert t.at_level(rows)["passes"] == 8
    rows["26-"].update(passed=False, returns=False, back={"status": "resolved"})
    rows["04+"].update(passed=False, along_mdeg=40.00001)
    rows["15+"].update(passed=False, along_mdeg=19.999999)
    rows["37-"].update(passed=False, returns=False, along_mdeg=None, status="unresolved")
    result = t.at_level(rows)
    assert (result["passes"], result["loaded"], result["returned"]) == (4, 7, 6)
    assert result["misses"] == {
        "26-": ["recovery"],
        "04+": ["high"],
        "15+": ["low"],
        "37-": ["load-unresolved"],
    }
    rows["37-"]["passed"] = True
    with pytest.raises(ValueError):
        t.at_level(rows)


def test_failed_first_load_kept():
    point = dict(
        load=-535, change=None, entry=dict(failure="solver stopped", audit=None, record=None)
    )
    trial = dict(points=[point], release=None)
    layout = dict(shares=t.service.op.layout("26"))

    def grade(level=1050, tag="26-"):
        return t.trajectory(trial, level, tag, None, layout, None)

    check = grade()
    assert not check["passed"] and not check["returns"] and check["at"] == -535
    assert check["along_mdeg"] is None and check["status"] == "stopped"
    for n in (1001, 1050.0, True):
        with pytest.raises(ValueError):
            grade(n)
    with pytest.raises(ValueError):
        grade(tag="26+")
    trial["release"] = {}
    with pytest.raises(ValueError):
        grade()


def test_changed_step_and_reassignment():
    draws = runner.op.archive(runner.ls.RAW, None, False)
    name = t.plan()["arms"]["shared"]
    half = draws[runner.ls.key(name, "half")]
    direction = half["directions"]["04+"]
    doc = runner.ls.original.settings()
    layout = dict(**doc["fields"]["04"], deflection_mdeg=37)

    def grade(trial, peak=1070):
        return t.trajectory(trial, peak, "04+", half["zero"]["record"], layout, doc["limits"])

    result = grade(direction)
    assert result["returns"] and len(result["hashes"]) == 3
    with pytest.raises(ValueError):
        grade(direction, 1065)
    for error in ("short", "sign", "offset", "release"):
        attempt = deepcopy(direction)
        if error == "short":
            attempt["points"].pop()
        elif error == "sign":
            attempt["points"][1]["load"] *= -1
        elif error == "offset":
            attempt["points"][1]["change"] += 0.01
        else:
            attempt["release"] = None
        with pytest.raises(ValueError):
            grade(attempt)


def test_checked_engine_and_cache(tmp_path):
    image = tmp_path / "sim-current"
    image.write_bytes(b"example")
    link = tmp_path / "sim"
    link.symlink_to(image)
    cfg = {"engine": runner.digest(image)}
    assert runner.engine(link, cfg) == image.resolve()
    image.write_bytes(b"other")
    with pytest.raises(ValueError):
        runner.engine(link, cfg)
    assert runner.unpack(dict(source="a", path=3), "a") == 3
    with pytest.raises(ValueError):
        runner.unpack(dict(source="a", path=3), "b")


@pytest.mark.skipif(not runner.OUT.exists(), reason="Awaiting the torque sweeps")
def test_report():
    doc = runner.json.loads(runner.OUT.read_bytes())
    assert runner.digest(runner.RAW) == doc["raw"]
    assert doc["protocol"] == t.PIN and doc["runner"] == runner.digest(Path(runner.__file__))
    assert doc["states"] == sum(
        len(r["hashes"]) for block in doc["directions"].values() for r in block.values()
    )
    assert doc["attempts"] == 320 and doc["baseline_checks"] == 24
    assert set(doc["directions"]) == set(t.jobs())
    levels = {k: {} for k in t.ARMS}
    for key, (arm, peak) in t.jobs().items():
        result = t.at_level(doc["directions"][key])
        assert result == doc["ratings"][arm][str(peak)]
        levels[arm][peak] = result
    assert t.decision(levels) == doc["primary_and_secondary"]
