"""Test the gear comparison independently of full simulations or model inference."""

import json
from pathlib import Path

import pytest

from atompile import gear_service as m


def rows(word):
    return [dict(key=list(k), records=[]) for k in m.grid.motion.cases([word])]


def test_both_brake_settings_join_by_gear():
    words = m.grid.PROGRAMS
    items = {k: rows(word)[::-1] + rows("not-used") for k, word in words.items()}
    fixed = m.low_groups(items)
    assert len(fixed) == 64
    assert [q["key"] for q in fixed] == [list(k) for k in m.grid.motion.cases(m.GROUPS["lower"])]
    assert len(set(m.GROUPS["crossed"]) & set(m.GROUPS["lower"])) == 2
    assert not set(m.GROUPS["parents"]) & set(m.GROUPS["crossed"])
    missing = items["uniform"].pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        m.low_groups(items)
    items["uniform"].extend([missing, missing])
    with pytest.raises(ValueError, match="Duplicate"):
        m.low_groups(items)


def test_power_cap_and_lower_of_two_steps():
    cases = [m.flight.pilot.start(i) for i in range(128)]
    pair = {
        p: {k: dict(ok=True, mean_torque_pN_nm=951.0) for k in cases} for p in m.grid.motion.PANELS
    }
    pair["5fs"][cases[11]]["ok"] = False
    pair["1.25fs"][cases[17]]["mean_torque_pN_nm"] = 853.02
    readings = list(m.decisions({"ring-94-indexed": pair}))
    assert len(readings) == 128
    assert readings[11]["fine"] and not readings[11]["passed"]
    assert readings[11]["lower_pN_nm"] is None
    assert readings[17]["lower_pN_nm"] == 853.02
    assert len({(q["opening"], q["motor"], q["start"]) for q in readings}) == 128
    with pytest.raises(ValueError):
        list(m.paired(None, "other"))


def test_completed_earlier_load_checks():
    d = {
        k: json.loads(Path(p).read_bytes())
        for k, p in (
            ("parent", "configs/service-motion.json"),
            ("original", "reports/service-loads.json"),
        )
    }
    state = m.parents(d)
    actual = list(m.signed(state))
    assert len(actual) == 96
    assert set(x["torque_pN_nm"] for x in actual) == {-1070, 1070}
    assert {k for k, v in state.items() if v["passed"]} == {
        "free-92",
        "free-96",
        "ring-94",
        "ring-96",
        "reference",
    }
    state["ring-94"]["directions"]["04+"]["load"] = 1060
    with pytest.raises(ValueError, match="direction"):
        list(m.signed(state))


def test_manifest_and_drawings():
    assert len(m.PLANS) == 16
    assert sum(m.COUNTS["launches"].values()) == 5120
    assert sum(m.COUNTS["paired"].values()) == 2560
    with pytest.raises(ValueError):
        m.evidence(sha256="invalid")
    with pytest.raises(ValueError):
        m.drawings({}, "fourth")
