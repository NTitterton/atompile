"""No solver is used. Test both elastic fixtures and a partial calculation."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from atompile import elastic_gears as a
from nanollm.workshop import elastic_points as b


@pytest.mark.parametrize("study,n,t", [("lighter", 12, 108), ("control", 3, 16)])
def test_existing(study, n, t):
    cases = list(b.runs(study))
    trial, readings = b.measurements(cases)
    assert trial.num_rows == n and readings.num_rows == t
    assert trial.to_pylist() == [c.trial for c in cases]
    for q, c in zip(trial.to_pylist(), cases, strict=True):
        part = readings.slice(q["offset"], q["saved"]).to_pylist()
        assert part == c.scalar
        values = a.inspect_readings(q, part)
        assert a.grade(q, values, b.settings()) == json.loads(q["result_json"])
    if study == "control":
        first, second, third = cases
        assert first.scalar[0]["state_sha256"] == third.scalar[0]["state_sha256"]
        assert first.scalar[0]["state_sha256"] != second.scalar[0]["state_sha256"]
        assert first.scalar[0]["step"] == "zero" and third.scalar[0]["step"] == "graph"
        assert json.loads(first.trial["result_json"])["0"]["status"] == "unresolved"


@pytest.mark.parametrize("kind,length", [("direct", 9), ("restart", 10)])
def test_opposites(kind, length):
    q = dict(study=kind, fixture=kind, arcs=[3, 7])
    plan = a.schedule(q)
    assert len(plan) == length and plan[-4:] == [(f"7.{i}", 7, i) for i in (500, -500, 1000, -1000)]
    for bad in ([3, True], [3, 4], [0], [3, 7, 6], [4, 0]):
        with pytest.raises(ValueError):
            a.schedule(dict(q, arcs=bad))


def test_serialize_multiple_faults():
    q = next(b.runs("control"))
    obs = a.inspect_readings(q.trial, q.scalar)
    expected = json.loads(q.trial["result_json"])
    assert tuple(b.settings()["sector-flex"]["limits"]) == a.ARC_LIMITS
    faults = [item for load, item in expected["0"]["invalid"] if load == 1000]
    assert faults == ["free_norm_eV_A", "balance_eV_A", "solver"]
    recovered = json.loads(b.encoded(b.settings()))
    assert a.grade(q.trial, obs, recovered) == expected
    recovered["sector-flex"]["limits"]["other"] = 1
    with pytest.raises(ValueError, match="residual"):
        a.grade(q.trial, obs, recovered)


def test_stock_mapping():
    stock = a.sector_tables.Stock.restore(b.archive.rotors().slice(0, 3).to_pylist())
    for study, size in (("control", 11274), ("lighter", None)):
        q = next(b.runs(study)).trial
        r = a.drawing(stock, q)
        assert len(r["atomic_numbers"]) == (size or q["sites"])
        for bad in (dict(carbon_sha256="a" * 64), dict(sites=9), dict(pair_mDa=1)):
            with pytest.raises(ValueError):
                a.drawing(stock, dict(q, **bad))


def test_wrong_fixture():
    q = next(b.runs("lighter"))
    for k, v in dict(
        index=True,
        sector=0,
        id="b",
        step="zero",
        torque_pN_nm=1000,
        axial_pN_nm=1.0,
        measured=False,
        external_force_pN=[0, 0, 0],
    ).items():
        corrupted = [dict(q.scalar[0], **{k: v}), *q.scalar[1:]]
        with pytest.raises(ValueError):
            a.inspect_readings(q.trial, corrupted)
    with pytest.raises(ValueError):
        a.inspect_readings(q.trial, q.scalar[:-1])
    with pytest.raises(ValueError):
        a.grade(q.trial, [], b.settings())


def fixture():
    z = np.array([6, 1, 6, 6, 1, 6])
    x = np.array([[0.0, 1, 0], [1, 1, 0], [18, 1, 0], [48, 1, 0], [49, 1, 0], [-48, -1, 0]])
    return dict(id="fixture", atomic_numbers=z, positions_angstrom=x)


def test_partial(tmp_path):
    rotor = fixture()
    x = rotor["positions_angstrom"]
    raw = np.column_stack((x, x)).astype("<f8").tobytes()
    pin = hashlib.sha256(raw).hexdigest()
    p = tmp_path / "zero.bin"
    p.write_bytes(raw)
    q = b.loaded(
        "direct",
        "direct",
        "fixture",
        [0, 4],
        [1],
        b.archive.c.stamp([1]),
        100,
        len(x),
        {"zero": pin},
        tmp_path,
        {},
        failure="Invalid force evaluation",
    )
    assert json.loads(q.trial["result_json"])["status"] == "unresolved"
    assert not q.scalar[0]["measured"]
    (point,) = a.checked(q.trial, rotor, q.scalar, q.states(tmp_path))
    assert point.diagnostics is None
    assert np.array_equal(point.data[:, :3], x)
    with pytest.raises(ValueError):
        a.inspect_readings(q.trial, [dict(q.scalar[0], energy_eV=0)])
    with pytest.raises(ValueError):
        list(a.checked(q.trial, rotor, q.scalar, []))
    p.write_bytes(raw[::-1])
    with pytest.raises(ValueError):
        list(q.states(tmp_path))


def test_separate_external_force():
    pytest.importorskip("ase")
    rotor = fixture()
    z, x = rotor["atomic_numbers"], rotor["positions_angstrom"]
    data = np.column_stack((x, -x))
    shared = dict(id="fixture", index=1, step="1", energy_eV=-10.0, torque_pN_nm=500, measured=True)
    for j in (None, 0, 4):
        structure = a.Point(dict(shared, sector=j), rotor, data, {}).ase()
        assert structure.get_potential_energy() == -10
        np.testing.assert_array_equal(structure.get_forces(), -x)
        loaded = structure.arrays["rim"]
        if j is None:
            assert "external_eV_A" not in structure.arrays
            assert loaded.sum() == 3 and structure.arrays["hub"].sum() == 2
        else:
            external = structure.arrays["external_eV_A"]
            assert loaded.sum() == 1 and z[loaded][0] == 6
            moment = np.cross(x, external).sum(0)[2] * a.EV_TO_PN_NM
            assert moment == pytest.approx(500) and structure.arrays["hub"].sum() == 1
    incomplete = a.Point(
        dict(shared, sector=0, energy_eV=None, measured=False), rotor, data, None
    ).ase()
    assert incomplete.calc is None
    np.testing.assert_array_equal(incomplete.arrays["forces_eV_A"], -x)
