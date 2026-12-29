"""Check the exact twelve drawings and score duplicate or missing nominations once."""

import copy
from pathlib import Path

import pytest


@pytest.fixture
def testbench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import lighter_response as response

    return response


def test_original_shaft_and_rim(testbench):
    doc = testbench.plan()
    parts, entries = testbench.drawings(doc)
    assert len(parts) == len(entries) == 12
    assert sum(len(q["entries"]) for q in entries.values()) == 18
    assert len({q["carbon_sha256"] for q in entries.values()}) == 12
    cfg, _ = testbench.rig.inputs()
    assert all(q["source"] in cfg["bodies"] for q in entries.values())
    assert min(entries, key=lambda x: entries[x]["pair_mDa"]) == "240317-refresh-434"
    next(iter(doc["nominations"].values()))["pair_mDa"] += 1
    with pytest.raises(ValueError, match="chemistry"):
        testbench.drawings(doc)


def test_only_passes_qualify(testbench):
    doc = testbench.plan()
    _, entries = testbench.drawings(doc)
    results = {k: dict(status="failed") for k in entries}
    results["240317-refresh-434"]["status"] = "unresolved"
    for key in ("240317-refresh-296", "240317-refresh-506", "240319-once-279"):
        results[key]["status"] = "passed"
    a, b, c = testbench.ranking(doc, entries, results).values()
    assert a["refresh"]["lightest"] == "240317-refresh-296"
    assert b["once"]["lightest"] is b["refresh"]["lightest"] is None
    assert list(c["once"]["outcomes"]) == ["240319-once-279"]
    assert c["once"]["outcomes"]["240319-once-279"]["minimum_percent"] == [50, 60, 70]
    empty = copy.deepcopy(doc)
    empty["selection"]["240319"]["refresh"]["choices"] = {"50": None}
    assert testbench.ranking(empty, entries, results)["240319"]["refresh"] == dict(
        lightest=None, outcomes={}
    )
    del results["240319-once-279"]
    with pytest.raises(ValueError, match="Missing outcome"):
        testbench.ranking(doc, entries, results)
    with pytest.raises(ValueError, match="lineup"):
        testbench.report({}, doc, entries, {})


def test_invalid_measurement(testbench):
    rows = {}
    doc = testbench.plan()
    _, entries = testbench.drawings(doc)
    cfg, _ = testbench.rig.inputs()
    for name in entries:
        rows[name] = [
            dict(
                index=i,
                load_pN_nm=v,
                angle_mdeg=-52 + 0.027 * v,
                max_departure_A=0.08 if v else 0.0,
                holding_pN_nm=v,
                mobile_norm_eV_A=0.0,
                net_torque_eV_rad=0.0,
                net_force_eV_A=0.0,
                repeat_force_eV_A=0.0,
                repeat_energy_eV=0.0,
                contacts=dict(lost_bonds=0, inner=0),
            )
            for i, v in enumerate(cfg["load_pN_nm"])
        ]
    results = testbench.report(cfg, doc, entries, rows)
    assert results["ranking"]["240317"]["refresh"]["lightest"] == "240317-refresh-434"
    rows["240317-refresh-434"][5]["holding_pN_nm"] -= 0.11
    results = testbench.report(cfg, doc, entries, rows)
    assert results["judgments"]["240317-refresh-434"]["status"] == "unresolved"
    assert results["ranking"]["240317"]["refresh"]["lightest"] == "240317-refresh-296"


def test_measurements(testbench):
    import json
    from collections import Counter

    from atompile.fetch import digest

    cfg, _ = testbench.rig.inputs()
    data = testbench.plan()
    _, entries = testbench.drawings(data)
    path = Path("reports/lighter-response.json")
    assert digest(path) == "78d930c58a0e07c9015568e1d57ec429c6562f6eb0da97ded643408f1de8c1d9"
    stored = json.loads(path.read_bytes())
    q = testbench.report(cfg, data, entries, stored["readings"])
    assert q == stored
    grades = q["judgments"]
    assert Counter(g["status"] for g in grades.values()) == {
        "passed": 7,
        "failed": 2,
        "unresolved": 3,
    }
    passed = {k for k, v in grades.items() if v["status"] == "passed"}
    best = min(passed, key=lambda k: entries[k]["pair_mDa"])
    assert best == "240317-refresh-296"
    assert entries[best]["pair_mDa"] == 115154128
    assert entries[best]["atoms"] == 9298
    assert max(grades[best]["return_site_A"]) < 0.000022
    assert 37.536 < min(grades[best]["loaded_mdeg"]) <= max(grades[best]["loaded_mdeg"]) < 37.551
    for k, v in grades.items():
        assert (v["status"] == "unresolved") == any(tag == "angle bound" for _, tag in v["invalid"])
        if v["status"] == "failed":
            assert min(v["loaded_mdeg"]) > 40
            assert entries[k]["pair_mDa"] < entries[best]["pair_mDa"]
    assert [arm["lightest"] for pair in q["ranking"].values() for arm in pair.values()] == [
        "240317-once-310",
        best,
        "240318-once-471",
        None,
        "240319-once-279",
        "240319-refresh-160",
    ]
    assert all(
        not r["contacts"]["lost_bonds"] and not r["contacts"]["inner"]
        for rows in q["readings"].values()
        for r in rows
    )
