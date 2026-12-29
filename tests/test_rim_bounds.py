"""Certify all sectors, including the ones that carry no force."""

import json
from fractions import Fraction
from pathlib import Path

import pytest

from atompile import rim_bounds as r


def ring():
    matrix = [[800 * int(i == j) for i in r.PORTS] for j in r.PORTS]
    forces = [[1 if j % 2 else -1, 1 if j < 4 else -1, 0] for j in r.PORTS]
    return matrix, forces


def test_equal():
    m, f = ring()
    for balanced in (True, False):
        q = r.certificate(m, f, dict(active=r.PORTS), balanced)
        assert q["minimum_mdeg"] == 100 and q["shares"] == ["1/8"] * 8
        assert q["lateral_pN"] == 0 and q["highest_integer_pN_nm"] == 400
        assert q["at_limit_mdeg"] == 40 and q["one_higher_mdeg"] > 40
    # Antisymmetric terms cannot contribute to a quadratic reading.
    m[1][0] = 99.2
    m[0][1] = -99.2
    assert r.minimum(m, f, r.PORTS, True)[0] == 100


def test_force_condition():
    m, f = ring()
    m[1][1] = 100
    free = r.certificate(m, f, dict(active=r.PORTS), False)
    balanced = r.certificate(m, f, dict(active=r.PORTS), True)
    assert free["lateral_pN"] > 0 == balanced["lateral_pN"]
    assert balanced["minimum_mdeg"] > free["minimum_mdeg"]
    assert Fraction(free["minimum_exact_mdeg"]) == Fraction(800, 15)


def test_unloaded():
    m, f = ring()
    with pytest.raises(ValueError, match="directions"):
        r.minimum(m, f, [0, 1, 2, 3], False)
    # A very stiff first sector can make every other contact unnecessary.
    for j in r.PORTS[1:]:
        m[0][j] = m[j][0] = 12
    m[0][0] = 10
    v, w, slack, mult = r.minimum(m, f, [0], False)
    assert v == 10 == mult[0]
    assert w[0] == 1 and not any(w[1:])
    assert min(slack[1:]) == 2
    with pytest.raises(ValueError, match="Infeasible"):
        r.minimum(m, f, r.PORTS, False)


def test_bad_data():
    m, f = ring()
    for active in ([], [0, 0], [-1], [8], [1, True]):
        with pytest.raises(ValueError):
            r.minimum(m, f, active, False)
    with pytest.raises(ValueError, match="Dependent"):
        r.minimum(m, f, [0], True)
    f[7][-1] = 1
    with pytest.raises(ValueError):
        r.minimum(m, f, r.PORTS, True)
    m[1][1] = 0
    with pytest.raises(ValueError, match="positive"):
        r.symmetric(m)
    m[1][1] = float("nan")
    with pytest.raises(ValueError):
        r.symmetric(m)


def test_plan(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import rim_bounds as study

    evidence = study.compute()
    if study.REPORT.is_file():
        assert json.loads(study.REPORT.read_bytes()) == evidence
    source = study.data.check(study.PLAN)
    for gear, rows in evidence["gears"].items():
        for arm, entries in rows.items():
            a = entries["balanced"]
            assert a["lateral_pN"] == 0
            for key, item in entries.items():
                assert item["minimum_mdeg"] > 40
                assert item["at_limit_mdeg"] <= 40 < item["one_higher_mdeg"]
                assert min(map(Fraction, item["reduced"])) >= 0
                if arm == "small":
                    ref = source["drawings"][gear][key]["8"]["deflection_mdeg"]
                    assert abs(ref - item["minimum_mdeg"]) < 1e-6
