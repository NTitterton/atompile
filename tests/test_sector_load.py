"""Independent signed-load and zero-energy checks."""

import pytest

from atompile import sector_flex as m

TOLERANCES = dict(residual=1e-6)


def points(k=1e6):
    """Exact work under a harmonic restraint of k pN nm per unit displacement."""
    return [
        dict(
            nominal_pN_nm=load,
            axial_pN_nm=load * 1.02,
            shift=load / k,
            energy_eV=3.75 + load**2 / 2 / k / m.EV_TO_PN_NM,
            solver=dict(refine=dict(finish="tolerance")),
            contacts=dict(inner=0, lost_bonds=0),
            residual=1.0e-6,
        )
        for load in m.LOADS
    ]


def test_stiffness():
    q = m.stiffness(points(), TOLERANCES)
    assert q["status"] == "resolved"
    assert q["amplitude_shift"] == pytest.approx(0)
    for load in m.LEVELS:
        pair = q["pairs"][str(load)]
        assert pair["secant_pN_nm"] == pytest.approx(1e6)
        assert pair["energy_error"] == pytest.approx(0.0, abs=2e-12)
        assert pair["work_eV"] == pytest.approx(pair["energy_eV"] * 2)
        assert pair["moment_fraction"] == pytest.approx(1.02)


def test_nonlinear():
    p = points()
    p[1]["shift"] *= 1.02
    p[4]["shift"] *= 0.96
    a = m.stiffness(p, TOLERANCES)
    assert a["pairs"]["500"]["asymmetry"] > 0
    assert a["pairs"]["1000"]["asymmetry"] > 0
    assert a["amplitude_shift"] == pytest.approx(1.01 / 0.98 - 1)
    assert a["pairs"]["1000"]["energy_error"] == pytest.approx(1 / 0.98 - 1)


def test_fault():
    rows = points()
    rows[0]["contacts"]["inner"] = 1
    q = m.stiffness(rows, TOLERANCES)
    assert q["status"] == "damaged"
    assert q["defects"] == [[0, "inner"]]
    rows[1]["residual"] = 1.01e-6
    rows[2]["solver"]["refine"]["finish"] = "iteration limit"
    rows[4]["shift"] = 0.0
    q = m.stiffness(rows, TOLERANCES)
    assert q["status"] == "unresolved" and q["amplitude_shift"] is None
    assert q["invalid"] == [[500, "residual"], [-500, "solver"], [1000, "nonpositive response"]]


def test_classes():
    base = m.stiffness(points(), TOLERANCES)
    missed = m.compare(base, base, 1999.0)
    assert missed["grade"] == "missed" and not missed["spring_pass"]
    improved = points(1003000.0)
    q = m.compare(base, m.stiffness(improved, TOLERANCES), 2000.0)
    assert q["grade"] == "passed" and q["spring_pass"]
    assert q["ppm"]["500"] == pytest.approx(3000)
    improved[-2:] = points(1001000.0)[-2:]
    p = m.compare(base, m.stiffness(improved, TOLERANCES), 2100.0)
    assert p["grade"] == "mixed" and p["spring_pass"]
    improved[0]["residual"] = 1.0
    bad = m.compare(base, m.stiffness(improved, TOLERANCES), 7800.0)
    assert bad["grade"] == "unavailable"
    total = m.summary([missed, q, p, bad])
    assert total["count"] == 4 and total["resolved"] == 3
    assert total["grades"] == {
        "miss.missed": 1,
        "pass.mixed": 1,
        "pass.passed": 1,
        "pass.unavailable": 1,
    }
    assert total["observed"]["max_gap_ppm"] == pytest.approx(2000)
    assert m.summary([bad])["observed"] is None


def test_bad_points():
    for bad in (
        dict(shift=float("nan")),
        dict(residual=-1),
        dict(nominal_pN_nm=1000.0),
        dict(contacts=dict(inner=False, lost_bonds=0)),
        dict(solver=dict(refine=dict(finish="ok")), energy_eV=None),
    ):
        rows = points()
        rows[3].update(bad)
        with pytest.raises(ValueError):
            m.stiffness(rows, TOLERANCES)
    with pytest.raises(ValueError):
        m.stiffness(list(reversed(points())), TOLERANCES)
    x = points()
    x[0]["shift"] = 0.01
    with pytest.raises(ValueError):
        m.stiffness(x, TOLERANCES)
    with pytest.raises(ValueError):
        m.compare({}, {}, float("nan"))
