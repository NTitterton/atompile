"""Check the measured seat scans, force controls and paired grades."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.workshop import prepared_launch as job

s, m = job.solver, job.api


def test_new_geometry_changes_inertia_without_changing_the_brake():
    r = SimpleNamespace(inertia=2.0)
    q = SimpleNamespace(inertia=5.0)
    mesh = SimpleNamespace(driver=r, follower=q, ratio=0.5)
    earlier = dict(
        cold=True,
        clock=3,
        request=dict(scale=1.0),
        ratio=0.5,
        span_angstrom=81.5,
        axial_angstrom=-5.75,
        torque_pn_nm=535,
        gain=1.0,
        drag_ev_ps=9.0,
        driver_inertia_ev_ps2=3.0,
        follower_inertia_ev_ps2=6.0,
    )
    source = s.control(mesh, earlier, 3, 0.12)
    assert (
        source["drag_ev_ps"] == 9.0
        and source["driver_inertia_ev_ps2"] == 2 * s.dynamics.INERTIA_CONVERSION
    )
    assert source["follower_inertia_ev_ps2"] == 5 * s.dynamics.INERTIA_CONVERSION
    assert source["initial_phase_teeth"] == 0.12 and earlier["driver_inertia_ev_ps2"] == 3.0
    with pytest.raises(ValueError):
        s.control(mesh, earlier, 4, 0.12)


def test_wrong_axis_or_component_is_detected():
    q = dict(
        id=0,
        source="X",
        drawing="X",
        direction="cold_forward",
        position=0,
        alignment="middle",
        driver_rad=0.0,
        follower_rad=1.0,
    )
    observed = dict(
        energy_eV=0.01,
        force_eV_A=[1.0, 0.0, 0.0],
        input_pN_nm=-1.0,
        output_pN_nm=2.0,
        gap=0.83,
        support_nN=m.peaks.force.NN,
    )
    record = dict(q, contact=observed, flags=[], B_nN=observed["support_nN"])

    def contacts(pose):
        assert pose == [0.0, 1.0, 81.5, -5.75]
        c = 1 / m.peaks.force.EV_TO_PN_NM
        return np.array([0.01, 1, 0, 0, c, -2 * c, 2.5, 0.83])

    mesh = {"X": SimpleNamespace(contacts=contacts)}
    cfg = dict(shafts_A=m.peaks.AXIS, control_poses=1, control_eligible=1, contact_tolerance=1e-8)
    assert s.cross_check(cfg, [q], [record], mesh)["max_field_error"] < 1e-12
    observed["output_pN_nm"] = -2.0
    with pytest.raises(ValueError):
        s.cross_check(cfg, [q], [record], mesh)


def test_reversed_tasks(tmp_path):
    a, b = job.PHASES
    assert len(job.jobs(a)) == 128 and job.jobs(a) == job.jobs(b)[::-1]
    k = job.jobs(a)[0]
    for phase in job.PHASES:
        tmp = job.path(tmp_path, phase, k)
        tmp.parent.mkdir()
        job.store.save(
            tmp, dict(run="abc", phase=phase, key=k, rows=dict.fromkeys(m.METHODS)), job.LIMIT
        )
    assert len(job.repeated(tmp_path, k, "abc")) == 8
    with pytest.raises(ValueError):
        job.repeated(tmp_path, k, "xyz")


def test_public_seats():
    if not job.PLAN.is_file():
        pytest.skip("Awaiting both isolated shape scans")
    doc = json.loads(job.PLAN.read_bytes())
    assert doc["protocol"] == m.PIN and doc["runner"] == job.digest(job.Path(job.__file__))
    assert doc["solver"] == job.digest(job.Path(s.__file__))
    assert doc["scoring"] == job.digest(job.Path(m.__file__))
    assert doc["archive"] == job.digest(job.ARCS)
    controls = doc["controls"]
    assert len(controls["excluded"]) == 18 and len(controls["cases"]) == 238
    assert controls["max_field_error"] <= 1e-8 and controls["max_support_error_nN"] <= 1e-8
    book = job.store.read(job.ARCS, job.store.LIMIT)
    assert job.hash_of(book) == doc["payload"] and len(book) == 32
    for k, scan in book.items():
        row = doc["positions"][k]
        assert row["equilibria"] == scan["equilibria"]
        p = m.inspect(scan, row["old_middle_pitch"])
        assert {key: value[2] for key, value in p.items()} == row["setup"]


def test_public_grades():
    if not job.REPORT.is_file():
        pytest.skip("Awaiting paired motion measurements")
    doc = json.loads(job.REPORT.read_bytes())
    assert doc["positions"] == job.digest(job.PLAN) and doc["attempts"] == 1024
    rows = job.store.read(job.RESULTS, job.store.LIMIT)
    assert job.hash_of(rows) == doc["payload"] and job.digest(job.RESULTS) == doc["archive"]
    assert [tuple(q["key"]) for q in rows] == job.jobs(job.PHASES[0])
    assert doc["steps"] == sum(job.steps_in(r["rows"]) for r in rows)
    for name in m.NAMES:
        g = doc["grades"][name]
        for key, c in g["paired"].items():
            assert c["after"] == c["retained"] + len(c["gained"])
            assert c["before"] == c["retained"] + len(c["lost"])
            assert c["before"] + len(c["gained"]) + len(c["neither"]) == 32
            windows = (
                g["transferred"] if key == "transferred" else g["prepared"]["through_window"][key]
            )
            assert c["after"] == len(m.original(windows))
