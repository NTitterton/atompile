"""Numerical and decision checks for paired changes to wheel spacing."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

from atompile import split_mount as p


def fixture():
    def row():
        return dict(
            ok=True,
            first=True,
            rejected=[],
            first_failure=None,
            window_passes=[True] * 3,
            work_eV=12.0,
            uniform_eV=9.0,
            supply_eV=13.0,
            torque_pN_nm=900.0,
        )

    return {
        name: {
            (arm, *j): {s: row() for s in p.drive.STEPS} for arm, j in product(p.PROFILES, p.STARTS)
        }
        for name in p.WHEELS
    }


def miss(pairs, name, arm="chosen", start=p.TRACK, step="1.25fs"):
    pair = pairs[name][arm, *start]
    pair[step].update(
        ok=False,
        rejected=["settled"],
        first_failure=3,
        window_passes=[True, True, False],
        work_eV=0.0,
        uniform_eV=0.0,
        supply_eV=None,
        torque_pN_nm=None,
    )


def test_settings_and_existing_panel():
    cfg = p.settings()
    report = p.light.read(p.nominal.OUT, cfg["sources"][str(p.nominal.OUT)])
    p.nominal_check(report)
    assert len(set(p.schedule())) == len(p.schedule()) == 192
    assert all(x[1] != p.OLD for x in p.schedule())
    assert [p.drive.location(p.PARENT, a, p.INDEX)[0] for a in p.PROFILES] == [
        80.5,
        80.25,
        80.75,
        80.5,
    ]
    for missing in [[], [[p.OLD, 0, "cold_forward"]]]:
        report["reference_result"]["motion"]["misses"] = missing
        with pytest.raises(ValueError):
            p.nominal_check(report)


def test_exact_same_start_required():
    chamber = fixture()
    assert not p.compare(chamber)["decision"]["primary"]
    miss(chamber, p.PARENT)
    strict = p.compare(chamber)
    assert strict["decision"]["primary"] and strict["decision"]["strict"]
    assert strict["decision"]["gained"] == [list(p.TRACK)]
    assert strict["decision"]["lost"] == []
    ref = strict["scores"][p.PARENT]
    assert len(ref["complete"]) == 31 and ref["pooled"]["passing"] == 95
    assert ref["pooled"]["mean_eV"] == 95 * 12 / 96
    assert ref["results"]["chosen"]["disagreements"] == [[p.OLD, *p.TRACK]]
    assert ref["position_1_forward"][p.OLD]["1.25fs"]["first_failure"] == 3
    assert ref["feedback_vs_step"]["only_second"] == [list(p.TRACK)]
    miss(chamber, p.CHILD, "step")
    control = p.compare(chamber)
    assert control["decision"] == strict["decision"]
    assert control["scores"][p.CHILD]["results"]["step"]["passing"] == 31
    miss(chamber, p.CHILD, "minus", (1, "cold_reverse"), "5fs")
    tied = p.compare(chamber)
    assert not tied["decision"]["primary"] and not tied["decision"]["strict"]
    assert tied["decision"]["complete_change"] == 0 and len(tied["decision"]["common"]) == 30
    assert tied["decision"]["gained"] == [list(p.TRACK)]
    assert tied["decision"]["lost"] == [[1, "cold_reverse"]]
    miss(chamber, p.PARENT, "plus", (2, "cold_forward"), "5fs")
    win = p.compare(chamber)
    assert win["decision"]["primary"] and not win["decision"]["strict"]
    assert all(len(x) == 31 for x in win["scores"][p.PARENT]["complete_by_step"].values())
    assert len(win["scores"][p.PARENT]["complete"]) == 30


def test_mass_and_work():
    pairs = fixture()
    miss(pairs, p.PARENT)
    for launch in pairs[p.CHILD].values():
        launch["1.25fs"]["work_eV"] = 9.0
    doc = p.compare(pairs)
    assert doc["decision"]["primary"] and not doc["decision"]["strict"]
    assert doc["decision"]["work_change_eV_per_kDa"] < 0
    assert doc["scores"][p.CHILD]["pooled"]["mean_eV_per_kDa"] == 9e6 / p.MASS[p.CHILD]
    assert doc["differences"]["pooled"]["both"] == 95
    assert doc["differences"]["pooled"]["only_first"] == [[p.OLD, *p.TRACK]]


def test_bad_input():
    pairs = fixture()
    with pytest.raises(ValueError):
        p.compare({p.CHILD: pairs[p.CHILD]})
    subset = deepcopy(pairs)
    del subset[p.CHILD]["minus", *p.TRACK]
    with pytest.raises(ValueError):
        p.compare(subset)
    del pairs[p.PARENT]["step", *p.TRACK]["5fs"]
    with pytest.raises(ValueError):
        p.compare(pairs)


def test_replay_when_available():
    if not p.OUT.exists() and not p.RAW.exists():
        pytest.skip("Await split wheel and parent tests at the new spacings")
    assert p.OUT.is_file() and p.RAW.is_file()
    import json

    from scripts.workshop import split_mount as runner

    summary = json.loads(p.OUT.read_bytes())
    assert summary["protocol"] == p.PIN and summary["archive"] == p.digest(p.RAW)
    rows = runner.d.store.read(p.RAW, runner.LIMIT)
    source = runner.setup("check")
    checked = runner.assess(source, rows)
    assert runner.encode(dict(**checked, archive=p.digest(p.RAW))) == p.OUT.read_bytes()
    rows[0]["key"][2] = 1
    with pytest.raises(ValueError):
        runner.assess(source, rows)
    assert not Path(p.RAW).is_symlink()
