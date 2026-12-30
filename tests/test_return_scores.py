"""Keep service calibration, twist, recovery and complete test counts distinct."""

import gzip
import json
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import return_scores as g


def read(name):
    path = Path("reports") / name
    return json.loads(
        gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes()
    )


def test_compare_with_original():
    original = g.task.identify(read("service-loads.json"))
    untouched = g.compare(original, original)
    assert untouched["passed"] == untouched["returned"] == 23 and untouched["valid"] == 24
    assert not untouched["recovered"] and not untouched["lost"]
    candidate = deepcopy(original)
    cases = g.earlier.cycles(candidate)
    cases[g.task.FAILED].update(passed=True, returns=True)
    with pytest.raises(ValueError):
        g.compare(original, candidate)
    candidate["full"] = True
    assert g.compare(original, candidate)["passed"] == 24
    candidate["full"] = False
    cases["low", "37+"]["passed"] = False
    new = g.compare(original, candidate)
    assert new["recovered"] and new["passed"] == 23 and new["lost"] == ["low.37+"]


def test_same_push_and_each_zero():
    info = read("service-loads-plan.json")
    base = read("opposed-loads-plan.json")
    records = read("service-loads.json.gz")
    public = read("service-loads.json")
    for key, row in records[g.LEVEL].items():
        profile = info["profiles"][key]
        test = dict(row, loads={g.TAG: row["loads"][g.TAG]})
        single = g.one(test, profile, base["fields"], base["limits"])
        assert single == public["bodies"][key]["levels"][g.LEVEL]["directions"][g.TAG]
        with pytest.raises(ValueError):
            g.one(row, profile, base["fields"], base["limits"])
        with pytest.raises(ValueError):
            g.one(dict(test, magnitude=g.N - 5), profile, base["fields"], base["limits"])
        invalid = dict(test, zero=dict(record=None, audit=None, failure="No common zero"))
        with pytest.raises(ValueError):
            g.one(invalid, profile, base["fields"], base["limits"])


def test_spring_recalibration():
    parent = g.task.PARENT
    settings = read("service-loads-plan.json")
    draws = read("load-paths-plan.json")
    controls = settings["calibration"]
    item = draws["nominees"][parent]
    targets = g.profile(item, controls)
    assert targets["estimates"] == settings["profiles"][parent]["estimates"]
    assert targets["follower_atoms"] == settings["profiles"][parent]["follower_atoms"]
    new = read("return-exchange-plan.json")
    estimates = [g.profile(c, controls)["estimates"] for c in new["children"]]
    assert all(k != targets["estimates"] for k in estimates)
    for i in (-1, True, 88, 0.0):
        with pytest.raises(ValueError):
            g.name(new, i)


def test_screen_categories():
    result = {
        i: dict(valid=True, margin_mdeg=0.0, passed=True, returns=True) for i in range(g.task.TOTAL)
    }
    result[1].update(passed=False, returns=False)
    result[2].update(passed=False, margin_mdeg=-1.0)
    result[3].update(passed=False, returns=False, margin_mdeg=-1.0)
    result[4].update(passed=False, valid=False, margin_mdeg=None)
    assert g.summarize(result) == dict(
        passed=84, no_return=1, outside=1, outside_and_no_return=1, unresolved=1
    )
    result[4]["passed"] = True
    with pytest.raises(ValueError):
        g.summarize(result)
    del result[4]
    with pytest.raises(ValueError):
        g.summarize(result)


def test_matching_previous_high_load():
    before = read("service-loads.json")
    base = read("opposed-loads-plan.json")
    key = g.task.PARENT
    profile = read("service-loads-plan.json")["profiles"][key]
    reported = read("service-loads.json.gz")
    # Reuse the unchanged baseline here to exercise both comparisons on identical data.
    rows = {level: {key: reported[level][key]} for level in g.s.LEVELS}
    pin = rows["high"][key]["plan"]
    drawing = {"children": [dict(carbon_sha256=key)]}
    readings = [g.task.identify(before)["levels"][g.LEVEL]["directions"][g.TAG]]
    first = dict(finalists=[0], nominations={"league": 0}, extra={}, readings=readings)
    sample = deepcopy(rows["high"])
    args = (
        drawing,
        first,
        sample,
        before,
        pin,
        {key: profile},
        rows,
        base["fields"],
        base["limits"],
    )
    answer = g.complete(*args)
    assert not answer["primary"] and answer["methods"]["league"]["passed"] == 23
    assert answer["bodies"]["0"]["levels"] == before["bodies"][key]["levels"]
    sample[key]["zero"]["record"]["state_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="complete test"):
        g.complete(*args)
