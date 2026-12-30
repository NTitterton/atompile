"""A service pass requires a single drawing to succeed at every setting."""

import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import service_loads as a
from atompile.fetch import digest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import service_loads

    return service_loads


def point(n, angle=30.0):
    signed = math.copysign(angle, n) if n else 0
    shift = math.radians(signed / 1000)
    record = dict(
        nominal_pN_nm=n,
        shift=shift,
        axial_pN_nm=float(n),
        energy_eV=0.0,
        solver=dict(refine=dict(finish="tolerance")),
        contacts=dict(inner=0, lost_bonds=0),
    )
    proof = dict(delta_eV=0.0, delta_eV_A=0.0, shift=shift, axial_pN_nm=float(n))
    state = dict(record=record, audit=proof, failure=None)
    if n:
        proof.update(
            readings_mdeg=[signed] * 8, net_pN=[n / 1000, 0.0, 0.0], work_eV=n * shift / a.rt.EV
        )
        end = point(0)
        end["audit"].update(
            loaded_shift=shift,
            change_eV=0.0,
            release_drop_eV=0.0,
            unloaded={k: dict(maximum_A=1e-5) for k in ("C", "H")},
        )
        state["release"] = end
    return state


def row(n):
    return dict(
        zero=point(0),
        magnitude=n,
        loads={a.key(k, d): point(n * d) for k, d in a.AXES},
    )


@pytest.fixture
def fields():
    return {p: dict(shares=a.op.layout(p), net_pN=[1.0, 0.0, 0.0]) for p in a.PAIRS}


def estimates():
    return {a.key(k, d): dict(deflection_mdeg=100.0, extrapolated=False) for k, d in a.AXES}


def test_schedule():
    assert a.schedule(120, 80) == dict(low=320, middle=400, high=480)
    assert a.operating_point(121) == 315
    with pytest.raises(ValueError):
        a.schedule(120, 120)
    assert a.schedule(60, 30) == dict(low=640, middle=960, high=1280)
    assert a.schedule(43.671268198688544, 30.267979858115876) == dict(
        low=875, middle=1070, high=1265
    )
    for peaks in ((20, 40), (120, 119), (1e6, 1e2)):
        with pytest.raises(ValueError):
            a.schedule(*peaks)
    for value in [0, None, math.inf, math.nan, True]:
        with pytest.raises(ValueError):
            a.operating_point(value)


def test_signed_torques(lab):
    old, new = lab.fixed()
    gear = lab.parts(old, new)["reference"]
    z, x = gear.atoms.numbers, gear.atoms.xyz
    shares = a.op.layout("04")
    base = lab.op.cycles.frame(gear, shares)
    _, unit = a.rt.state.applied(z, x, shares)
    zero = np.column_stack((x, np.zeros_like(x)))
    for m in (875, 1000, 1070, 1265):
        frame = lab.ServiceFixture(**vars(base), magnitude=m)
        assert not frame.external(0).any()
        idx = frame.order
        for n in (m, -m):
            data = np.column_stack((x + unit * n * 0.4, -unit * n / a.rt.EV))
            np.testing.assert_allclose(frame.external(n), -data[idx, 3:], rtol=1e-13, atol=1e-15)
            row = lab.p.model.diagnostics(frame, x[idx], data[idx, :3], 1.0, data[idx, 3:], n)
            proof = a.check(z, x, shares, zero, data, row)
            assert proof["work_eV"] > 0
            assert proof["axial_pN_nm"] == pytest.approx(n)
            if m <= 1000:
                assert proof == a.rt.check(z, x, shares, zero, data, row)
            else:
                with pytest.raises(ValueError):
                    base.external(n)
                with pytest.raises(ValueError):
                    a.rt.check(z, x, shares, zero, data, row)
            with pytest.raises(ValueError):
                a.check(z, x, shares, zero, data, dict(row, nominal_pN_nm=n + 1))
        for other in (m + 5, m - 5, float(m), True):
            with pytest.raises(ValueError):
                frame.external(other)


def test_fit():
    assert a.response(3, [2, 8], [6, 4]) == pytest.approx((6, False))
    assert a.response(1.5, [2, 8], [6, 4]) == pytest.approx((10, True))
    with pytest.raises(ValueError):
        a.response(3, [2, 8], [2, 9])


def test_bounds(fields):
    sample = row(300)
    cfg = dict(estimates=estimates())
    result = a.evaluate(sample, 300, cfg, fields, {})
    assert result["passed"] and result["margin_mdeg"] == pytest.approx(10)
    assert result["returned"] == 8 and result["predicted"]
    sample["loads"]["15-"] = point(-300, 40.00001)
    result = a.evaluate(sample, 300, cfg, fields, {})
    assert not result["passed"] and result["successes"] == 7
    assert result["margin_mdeg"] < 0 and result["returned"] == 8
    sample["loads"]["26+"] = point(300, 19.99)
    sample["loads"]["37+"]["release"]["audit"]["unloaded"]["C"]["maximum_A"] = 0.011
    assert a.evaluate(sample, 300, cfg, fields, {})["successes"] == 5
    sample["loads"]["04+"]["audit"]["net_pN"][0] = 1
    with pytest.raises(ValueError):
        a.evaluate(sample, 300, cfg, fields, {})


def test_missing(fields):
    sample = row(300)
    sample["loads"]["04+"] = dict(failure="stopped", record=None, audit=None, release=None)
    cfg = dict(estimates=estimates())
    u = a.evaluate(sample, 300, cfg, fields, {})
    assert u["valid"] == 7 and u["margin_mdeg"] is None and not u["passed"]
    del sample["loads"]["04+"]
    with pytest.raises(ValueError):
        a.evaluate(sample, 300, cfg, fields, {})
    sample = row(300)
    sample["zero"]["record"]["solver"]["refine"]["finish"] = "limit"
    bad = a.evaluate(sample, 300, cfg, fields, {})
    assert not bad["passed"] and bad["valid"] == 0 and bad["returned"] == 0
    sample["zero"] = dict(failure="no zero", record=None, audit=None)
    with pytest.raises(ValueError):
        a.evaluate(sample, 300, cfg, fields, {})


def test_gaps_and_ties():
    values = dict(low=200, middle=250, high=300)

    def case(which, mass):
        stages = {
            k: dict(passed=k in which, predicted=True, margin_mdeg=1 if k in which else -1)
            for k in values
        }
        return dict(mass_mDa=mass, **a.group(stages, values))

    first = case(["low", "high"], 115000000)
    second = case(["middle"], 116000000)
    third = case(list(values), 133000000)
    assert first["peak_pN_nm"] == 300 and first["prefix_pN_nm"] == 200
    assert second["prefix_pN_nm"] is None
    result = a.event(dict(A=first, B=second, C=third, D=deepcopy(third)))
    assert result["masses"]["all"]["lightest"] == ["C", "D"]
    assert not result["masses"]["all"]["correct"]
    assert result["masses"]["all"]["successful_selections"] == []
    cap = result["budgets"]["90"]
    assert cap["highest"]["lightest"] == ["A"]
    assert cap["contiguous"]["torque_pN_nm"] == 200
    assert a.event({})["budgets"]["98"]["highest"]["torque_pN_nm"] is None
    assert a.event(dict(A=first, B=second))["masses"]["all"]["lightest"] == []


def mock_calibrators(lab):
    old, plan = lab.fixed()
    profiles = {}
    for name, angle in zip(a.CALIBRATION, (120, 80), strict=True):
        layouts = {}
        for pair in a.PAIRS:
            cases = [dict(load=s * 1000, valid=True, along_mdeg=angle) for s in a.SIGNS]
            layouts[pair] = dict(directions=cases)
        profiles[name] = dict(
            layouts=layouts,
            main=dict(valid=8, worst_mdeg=angle),
            zero="resolved",
            mass_mDa=old["roster"][name]["mass_mDa"],
        )
    return old, plan, dict(gears=profiles)


def test_nominees(lab, fields):
    old, plan, control = mock_calibrators(lab)
    doc = a.predict(old, control, plan)
    assert len(doc["profiles"]) == 12
    assert doc["torques"] == a.schedule(120, 80)
    assert all(
        x["deflection_mdeg"] == 120 for x in doc["profiles"]["spring-ring"]["estimates"].values()
    )
    batch = {
        k: {name: dict(name=name, level=k, **row(n)) for name in doc["profiles"]}
        for k, n in doc["torques"].items()
    }
    stats = a.score(doc, batch, fields, {})
    assert stats["summary"]["successes"] == 240
    assert stats["calibration_checks"]["pushes"] == 48
    assert len(stats["combined"]["masses"]["all"]["qualifying"]) == 10
    batch["middle"]["reference"]["zero"]["record"]["energy_eV"] = -0.03
    with pytest.raises(ValueError):
        a.score(doc, batch, fields, {})
    control["gears"]["reference"]["main"]["valid"] = 7
    with pytest.raises(ValueError):
        a.predict(old, control, plan)


def test_sources(lab):
    old, new = lab.fixed()
    parts = lab.parts(old, new)
    assert set(parts) == set(a.CALIBRATION) | set(new["roster"])
    assert all(len(body.atoms) > 9000 for body in parts.values())


def test_inventory(lab, tmp_path):
    sample = row(300)
    for pair in a.PAIRS:
        (tmp_path / pair).mkdir()
    content = bytes(48)
    states = lab.states(sample)
    assert len(states) == 17
    for name, entry in states.items():
        file = tmp_path / name
        file.write_bytes(content)
        entry["record"]["state_sha256"] = digest(file)
    (tmp_path / "record.json").write_bytes(lab.encode(sample))
    lab.inspect(tmp_path, sample, 1)
    (tmp_path / "04/-300.bin").write_bytes(bytes([1]) * 48)
    with pytest.raises(ValueError):
        lab.inspect(tmp_path, sample, 1)


def test_published(lab):
    if not lab.PLAN.exists():
        pytest.skip("Awaiting calibration")
    info, old, _ = lab.locked(digest(lab.PLAN))
    assert len(info["profiles"]) == 12
    if not lab.OUT.exists():
        pytest.skip("Awaiting service measurements")
    rows = lab.op.archive(lab.RAW, None, False)
    report = lab.result(info, digest(lab.PLAN), old, rows)
    assert lab.encode(report) == lab.OUT.read_bytes()
    assert report["summary"]["pushes"] == 240
