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
