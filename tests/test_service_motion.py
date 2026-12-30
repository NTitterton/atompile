"""The lightest compliant design gets no credit for a broken drive."""

import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pytest

from atompile import service_motion as s


def read(path):
    return json.loads(Path(path).read_bytes())


def inputs():
    return read("configs/service-motion.json"), read("reports/service-loads.json")


def test_fixed_reference_and_different_brake():
    cfg, _ = inputs()
    base = read("configs/five-loads.json")
    opts = s.settings(cfg, base)
    assert opts["loads_pN_nm"][2] == 1070 and base["loads_pN_nm"][2] == 925
    with pytest.raises(ValueError):
        s.settings(cfg, opts)
    for k, v in (
        ("controls", []),
        ("static_directions", 7),
        ("load_pN_nm", 1062.5),
        ("settings", {}),
    ):
        with pytest.raises(ValueError):
            s.settings({**cfg, k: v}, base)


def test_static_identity():
    cfg, old = inputs()
    info = s.static(cfg, old)
    assert {k for k, x in info.items() if x["compliant"]} == {
        "free-92",
        "free-96",
        "ring-94",
        "ring-96",
        "reference",
    }
    assert info["free-92"]["mass_mDa"] == 125077509
    for k, v in (("mass_mDa", 1), ("key", "reference")):
        changed = deepcopy(cfg)
        changed["drawings"]["free-92"][k] = v
        with pytest.raises(ValueError):
            s.static(changed, old)
    old["bodies"]["reference"]["levels"]["middle"]["passed"] = False
    with pytest.raises(ValueError):
        s.static(cfg, old)


def panel():
    starts = list(product(range(16), s.motion.DRIVES, s.motion.STARTS))
    return {
        k: {
            p: {
                a: dict(
                    passed=True,
                    ok=True,
                    blocked=False,
                    status="completed",
                    rejected=[],
                    mean_torque_pN_nm=900.0,
                    supply_eV=50.0,
                    power_nW=10.0,
                    uniform_eV=32.0,
                    variable_eV=6.0,
                )
                for a in starts
            }
            for p in s.motion.PANELS
        }
        for k in s.NAMES
    }


def test_ties_static_exclusions_and_single_step_loss():
    d = panel()
    checks = s.static(*inputs())
    first = s.summary(d, checks)
    both = first["standings"]["both"]
    assert both["lightest"] == ["free-92"]
    assert both["maximum"]["90"] == {"names": [], "pN_nm": None}
    assert both["maximum"]["92"]["names"] == ["free-92"]
    assert both["maximum"]["94"]["names"] == ["free-92", "ring-94"]
    assert len(both["maximum"]["98"]["names"]) == 4
    a = (3, "torque", "cold_reverse")
    d["free-92"]["1.25fs"][a].update(ok=False, blocked=True, supply_eV=80.001)
    second = s.summary(d, checks)
    assert second["standings"]["speed"]["lightest"] == ["free-92"]
    assert second["standings"]["both"]["lightest"] == ["ring-94"]
    col = second["results"]["free-92"]["motion"]["both"]
    assert col["first_only"] == 1 and col["mean_with_zeros_pN_nm"] == 127 * 900 / 128
    assert col["guaranteed_pN_nm"] is None
    change = second["comparisons"]["ring-94/free-92"]["both"]
    assert change["matched"] == 127 and change["lost"] == [list(a)] and not change["gained"]
    assert change["candidate_energy"]["1.25fs"] == dict(work_eV=38, supply_eV=50)
    del d["free-92"]["1.25fs"][a]
    with pytest.raises(ValueError):
        s.summary(d, checks)


def test_no_qualified_start():
    d = panel()
    for gear in d.values():
        for val in gear["5fs"].values():
            val.update(passed=False, ok=False, rejected=["support"])
    r = s.summary(d, s.static(*inputs()))
    for item in r["standings"].values():
        assert item["mass_mDa"] is None and item["lightest"] == []
    assert r["comparisons"]["ring-94/free-92"]["both"]["reference_energy"]["5fs"]["work_eV"] is None
    assert r["results"]["ring-94"]["motion"]["both"]["mean_with_zeros_pN_nm"] == 0.0
