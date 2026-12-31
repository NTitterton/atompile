"""Test the mechanics and the historical and held-out launch receipts."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
from test_torque import native, pair
from test_torque_rise_run import source

from scripts.workshop import shaft_spacing as job

s, m = job.api, job.solver


def test_shape_and_moment_controls():
    a = SimpleNamespace(driver=1, follower=2)
    b = SimpleNamespace(driver=3, follower=4)

    def ids(mesh):
        return mesh.driver, mesh.follower

    assert [tuple(map(ids, m.assemble(a, b, name))) for name in s.PARTS] == [
        ((1, 2), (1, 2)),
        ((3, 2), (3, 2)),
        ((1, 4), (1, 4)),
        ((1, 2), (3, 4)),
        ((3, 4), (1, 2)),
        ((3, 4), (3, 4)),
    ]


@pytest.mark.parametrize("sign", [1, -1])
def test_only_measurements_and_separation_change(sign):
    p = dict(source(sign), span_angstrom=81.5, axial_angstrom=-5.75)
    mesh = pair()
    r = m.request(mesh, p, 5, 79.5)
    assert p["span_angstrom"] == 81.5 and r["span_angstrom"] == 79.5
    params = m.drive.parameters(mesh, r)
    assert params[:3] == [79.5, -5.75, 1.0]
    assert r["drag_ev_ps"] == p["drag_ev_ps"]
    assert params[8] == mesh.driver.inertia * m.baseline.dynamics.INERTIA_CONVERSION
    assert params[9] == mesh.follower.inertia * m.baseline.dynamics.INERTIA_CONVERSION
    assert params[10] == pytest.approx(np.exp(-0.005 * p["drag_ev_ps"] / params[9]))
    with pytest.raises(ValueError):
        m.request(mesh, p, 5, 77.0)


@native
def test_setup_and_motor_use_the_same_gap():
    mesh = pair()
    # Scale the moment independently for two noninteracting tiny rotors.
    p = dict(source(1), span_angstrom=81.5, axial_angstrom=-5.75)
    q = m.request(mesh, p, 5, 80.25)
    params = m.drive.parameters(mesh, q)[:14]
    fields = mesh.contacts(mesh.poses(0, 5.0, 80.25, -5.75))
    a = m.drive.torque.integrate(mesh, params, 32)
    b = m.drive.torque.integrate(mesh, params, 32, reference=True)
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-11)
    assert a[0, 12] == pytest.approx(fields[7])
    assert a[0, 6] == pytest.approx(fields[0])


def test_charge_new_path_and_count_missing_middle():
    angles = [0.01, None, 0.1, -0.08, 0.03]
    arc = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.86] for _ in range(257)]
    arc[74][0] = 0.037
    why = next(iter(m.baseline.seats.duty.UNSEATED))
    data = dict(equilibria=angles, missing={"-1070": why}, paths={(0.0).hex(): arc})
    opts = m.inspect(data, s.RULES)
    assert opts["nominal"][2]["extra_eV"] == 0.037
    assert opts["middle"][0] is None
    assert m.audit({"middle": None}, None, {"middle": opts["middle"]}, 1.0)["middle"][
        "reasons"
    ] == ["unseated"]
    with pytest.raises(ValueError):
        m.inspect(dict(data, missing={}), s.RULES)
    with pytest.raises(ValueError):
        m.inspect(dict(data, paths={}), s.RULES)


def test_seal_steps_and_directions(tmp_path):
    key = s.tasks("calibrate")[0]
    for phase in job.PHASES:
        folder = tmp_path / phase
        folder.mkdir()
        path = job.path(folder, key)
        obj = dict(phase=phase, run="sig", key=key, rows={"nominal": phase})
        job.store.save(path, obj, job.LIMIT)
        assert job.read(tmp_path, phase, key, "sig") == obj["rows"]
        with pytest.raises(ValueError):
            job.read(tmp_path, phase, key, "changed")
        with pytest.raises(ValueError):
            job.closed(folder, s.tasks("calibrate"))
    with pytest.raises(ValueError):
        job.both(tmp_path, key, "sig")


@pytest.mark.parametrize("stage", s.PHASES)
def test_archived_runs(stage):
    path = job.OUTPUTS[stage]
    if not path.exists():
        pytest.skip("Awaiting the spacing " + stage + " report")
    archive = path.with_suffix(".json.gz")
    report = json.loads(path.read_bytes())
    assert report["protocol"] == s.PIN and job.digest(archive) == report["archive"]
    payload = job.store.read(archive, job.ARC_LIMIT)
    assert job.fingerprint(payload) == report["payload"]
    assert [a["success"] for a in payload["history"]] == [True] * 16 + [False] * 16
    choice = None
    if stage == "confirm":
        previous = job.OUTPUTS["calibrate"]
        assert report["selection"] == job.digest(previous)
        choice = json.loads(previous.read_bytes())["winner"]
        assert report["choice"] == choice and report["rechecked"] == 16
        assert report["primary"] == report["gears"][s.FIRST]["odd"]["matched"]["nominal"]
    else:
        table = report["ranking"]
        assert len(table) == 30 and table == sorted(table, key=s.rank)
        assert {(v["span_A"], v["setting"]) for v in table} == set(product(s.SPANS, s.RULES))
        assert report["winner"] == {k: table[0][k] for k in ["span_A", "setting"]}
    count = 0
    for group, idx in zip(payload["records"], s.tasks(stage, choice), strict=True):
        assert group["key"] == list(idx) and set(group["rows"]) == set(
            s.labels(stage, idx[2], choice)
        )
        count += len(group["rows"])
    assert count == report["attempts"] == s.ATTEMPTS[s.PHASES.index(stage)]


@pytest.mark.parametrize("part", ["drawing", "prepared", "coordinates-only", "moments-only"])
def test_use_the_moment_after_indexing(monkeypatch, part):
    from dataclasses import dataclass

    @dataclass
    class Mount:
        machine: object

    def rotor(teeth, i):
        return SimpleNamespace(teeth=teeth, inertia=i)

    original = m.Mesh(rotor(8, 10.0), rotor(16, 11.0))
    final = m.Mesh(rotor(8, 20.0), rotor(16, 21.0))
    k = (s.FIRST, 2, "5fs", s.base.COLD[0])
    command = dict(source(1), span_angstrom=81.5, axial_angstrom=-5.75)
    init = SimpleNamespace(meshes={s.FIRST: original})
    loaded = SimpleNamespace(meshes={s.FIRST: final})
    env = SimpleNamespace(
        raw=init, source=SimpleNamespace(inputs=loaded, old={k: {"unloaded": {"result": command}}})
    )

    def shifted(fixture, case, step):
        assert case == 2 and step == "5fs"
        before = fixture.machine
        # Make the numerical difference large enough to test on any platform.
        driver = rotor(8, before.driver.inertia + 0.125)
        return m.Mesh(driver, before.follower), 81.5, -5.75, 5

    monkeypatch.setattr(
        job.previous.earlier.seats, "request", lambda inputs, key: (Mount(final), key[1])
    )
    monkeypatch.setattr(job.base, "setup", shifted)
    pair, cmd, moment = job.rig(env, (*k[:2], part, s.REF, *k[2:]))
    mounted = 10.125 if part in ("drawing", "coordinates-only") else 20.125
    contact = 10.125 if part in ("drawing", "moments-only") else 20.125
    assert pair.driver.inertia == contact
    assert cmd["driver_inertia_ev_ps2"] == mounted * m.baseline.dynamics.INERTIA_CONVERSION
    assert moment == mounted + 0.875
