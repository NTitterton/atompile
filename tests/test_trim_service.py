"""Decision tests independent of live solvers."""

import json
from pathlib import Path

import pytest

from atompile import trim_service as a


def test_plan():
    rule, base, parent = (
        json.loads(Path("configs", name + ".json").read_bytes())
        for name in ("trim-service", "five-loads", "service-motion")
    )
    assert a.settings(rule, base, parent)["loads_pN_nm"][a.SLOT] == 1070
    assert base["loads_pN_nm"][a.SLOT] == 925
    assert len(a.NAMES) == 13
    assert a.label("weakest", 32) == a.label("mean", 32)
    assert a.label("weakest", 36) != a.label("mean", 36)
    for pair in (("higher", 33), ("mean", 40), ("weakest", 29), ("mean", 33.0)):
        with pytest.raises(ValueError):
            a.label(*pair)
    for k, v in (
        ("unique", 20),
        ("profile", 975),
        ("signed", 4),
        ("limits_mDa", {}),
        ("common", []),
        ("drive", {**rule["drive"], "required": ["weakest-31"]}),
    ):
        with pytest.raises(ValueError):
            a.settings({**rule, k: v}, base, parent)


def panel():
    sizes = {k: dict(mass_mDa=122600000) for k in a.NAMES}
    sizes["both-32"]["mass_mDa"] = a.LIMITS["matched"]
    for k in ("weakest-36", "mean-36"):
        sizes[k]["mass_mDa"] = 122000000
    grades = {
        k: dict(**v, passed=False, returned=8, successes=7, nominal_pN_nm=1070)
        for k, v in sizes.items()
    }
    prior = dict(
        at1000={a.PRIMARY: dict(successes=8, returned=8), a.PROBE: dict(successes=4, returned=4)},
        parents={
            "free-92": dict(mass_mDa=a.e.START, compliant=True),
            "ring-90": dict(mass_mDa=a.LIMITS["matched"], compliant=False),
        },
    )
    return sizes, prior, grades


def test_retain_probes_and_ties():
    p, c, g = panel()
    z = a.grade(p, c, g)
    assert not z["passes"] and z["all"] == dict(lightest=[], mass_mDa=None, tested=13, passed=0)
    assert set(z["drive"]) == set(a.FIXED)
    assert set(z["savings_mDa"].values()) == {None}
    assert z["changes"][a.PRIMARY] == dict(successes=-1, returned=0)
    assert z["changes"][a.PROBE] == dict(successes=3, returned=4)
    g["both-32"].update(passed=True, successes=8)
    w = a.grade(p, c, g)
    assert w["budgets"]["matched"]["lightest"] == ["both-32"]
    assert w["all"]["passed"] == 1
    assert [q["passed"] for q in w["paths"].values()] == [1, 1]
    assert w["savings_mDa"]["ring-90"] == 0 and not w["budgets"]["small"]["lightest"]
    for k in ("weakest-36", "mean-36", a.PRIMARY):
        g[k].update(passed=True, successes=8)
    v = a.grade(p, c, g)
    assert v["passes"] and v["all"]["passed"] == 4
    assert v["budgets"]["small"]["lightest"] == ["mean-36", "weakest-36"]
    assert set(v["drive"]) == {*a.FIXED, "mean-36", "weakest-36"}
    assert v["savings_mDa"]["free-92"] == 3077509


def test_bad_results():
    for k, v in (
        ("successes", 8),
        ("successes", True),
        ("returned", 6),
        ("passed", 1),
        ("mass_mDa", 1),
        ("nominal_pN_nm", 1000),
    ):
        p, c, g = panel()
        g[a.PROBE][k] = v
        with pytest.raises(ValueError):
            a.grade(p, c, g)
    p, c, g = panel()
    del g["both-39"]
    with pytest.raises(ValueError):
        a.grade(p, c, g)
