"""The worst opposing pair must pass, even when the uniform diagnostic succeeds."""

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from atompile import opposed_loads as api
from atompile.fetch import digest


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import opposed_loads

    return opposed_loads


def step(load, deflection=30):
    shift = math.radians(deflection * load / 1000000)
    record = dict(
        nominal_pN_nm=load,
        shift=shift,
        axial_pN_nm=float(load),
        energy_eV=0.0,
        solver=dict(refine=dict(finish="tolerance")),
        contacts=dict(inner=0, lost_bonds=0),
    )
    audit = dict(delta_eV=0.0, delta_eV_A=0.0, shift=shift, axial_pN_nm=float(load))
    if load:
        x = deflection * load / 1000
        audit.update(
            readings_mdeg=[x] * 8,
            net_pN=[load / 1000, 0, 0],
            largest_mdeg=abs(x),
            work_eV=shift * load / api.shared.EV_TO_PN_NM,
        )
        off = step(0)
        off["audit"].update(
            loaded_shift=shift,
            change_eV=0.0,
            release_drop_eV=0.0,
            unloaded={k: dict(maximum_A=0.0001) for k in ("C", "H")},
        )
        return dict(failure=None, record=record, audit=audit, release=off)
    return dict(failure=None, record=record, audit=audit)


@pytest.fixture
def one():
    return dict(zero=step(0), loads={f"{k}.{v}": step(v) for k, v in api.CASES})


@pytest.fixture
def fields():
    return {k: dict(shares=api.layout(k), net_pN=[1, 0, 0], magnitude_pN=1.0) for k in api.GROUPS}


def test_shares():
    w = np.asarray([api.design.weights(api.layout(k)) for k in api.PAIRS])
    assert np.array_equal(w, np.tile(np.eye(4) / 2, (1, 2)))
    assert np.array_equal(w.mean(0), api.design.weights(api.layout("spread")))


def test_passes(one, fields):
    bodies = {k: dict(mass_mDa=m) for k, m in (("A", 8), ("B", 12), ("C", 8))}
    records = {k: deepcopy(one) for k in bodies}
    records["A"]["loads"]["spread.1000"] = step(1000, 100)
    result = api.score(bodies, records, fields, {})
    assert result["lightest"] == ["A", "C"] and result["passes"] == 3
    assert result["loaded"]["successes"] == 29 and result["loaded"]["returns"] == 30
    assert result["gears"]["A"]["passing_pairs"] == 4
    records["A"]["loads"]["26.-1000"] = step(-1000, 40.001)
    records["C"]["loads"]["15.1000"] = step(1000, 19.999)
    x = api.score(bodies, records, fields, {})
    assert x["lightest"] == ["B"] and x["gears"]["A"]["main"]["returns"] == 8
    assert x["gears"]["C"]["passing_pairs"] == 3
    records["B"]["loads"]["04.-1000"]["release"]["audit"]["unloaded"]["H"]["maximum_A"] = 0.0101
    assert api.score(bodies, records, fields, {})["lightest"] == []


def test_faults(one, fields):
    one["loads"]["04.-1000"] = dict(failure="stopped", record=None, release=None, audit=None)
    one["loads"]["37.1000"]["record"]["contacts"]["lost_bonds"] = 1
    one["loads"]["15.-1000"]["release"] = dict(failure="stopped", record=None, audit=None)
    z = api.evaluate(one, fields, {})
    assert z["main"]["valid"] == 6 and z["main"]["returns"] == 5
    assert z["main"]["worst_mdeg"] is None and z["passing_pairs"] == 1
    one["zero"]["record"]["solver"]["refine"]["finish"] = "limit"
    assert api.evaluate(one, fields, {})["main"]["valid"] == 0
    one["loads"].pop("26.-1000")
    with pytest.raises(ValueError):
        api.evaluate(one, fields, {})


@pytest.mark.parametrize(
    "field,value",
    [("net_pN", [1, 0, 0]), ("readings_mdeg", [30] * 8), ("work_eV", 0), ("largest_mdeg", 0)],
)
def test_sign_and_work(one, fields, field, value):
    one["loads"]["04.-1000"]["audit"][field] = value
    with pytest.raises(ValueError):
        api.evaluate(one, fields, {})


def test_identity(lab):
    lab.protocol()
    gears, roster = lab.drawings()
    assert len(gears) == 4 and roster["reference"]["mass_mDa"] == 136335168
    fields = lab.fixtures(gears)
    assert min(v["magnitude_pN"] for v in fields.values()) > 3
    assert max(v["magnitude_pN"] for v in fields.values()) < 8
    for key in api.PAIRS:
        frame = lab.cycles.frame(gears["reference"], api.layout(key))
        assert frame.hub.sum() == 1587
        assert not frame.load[frame.hub].any()
        assert np.cross(frame.x, frame.load).sum(0)[2] == pytest.approx(1)
        net = frame.external(-1000).sum(0) * 10 * api.shared.EV_TO_PN_NM
        assert np.allclose(-net, fields[key]["net_pN"], atol=1e-10, rtol=0)


def test_archive(lab, one, tmp_path):
    path = tmp_path / "archive.json.gz"
    assert lab.archive(path, one, True) == one
    assert lab.archive(path, one, False) == one
    with pytest.raises(ValueError):
        lab.archive(path, one, True)
    one["loads"].pop("04.-1000")
    with pytest.raises(ValueError):
        lab.archive(path, one, False)


def test_two_passes(lab, tmp_path):
    pin = "1" * 64
    stub = dict(failure="no zero", record=None, audit=None)
    v = dict(
        name="one",
        plan=pin,
        zero=stub,
        loads={f"{k}.{n}": dict(**stub, release=None) for k, n in api.CASES},
    )
    (tmp_path / "plan.sha256").write_bytes(pin.encode())
    m = {"one": {"follower_atoms": 34}}
    for k in ("first", "second"):
        here = tmp_path / k / "one"
        here.mkdir(parents=True)
        (here / "record.json").write_bytes(lab.encode(v))
    assert lab.collect(tmp_path, pin, m) == dict(one=v)
    (here / "zero.bin").touch()
    with pytest.raises(ValueError):
        lab.collect(tmp_path, pin, m)


@pytest.mark.skipif(
    not Path("reports/opposed-loads-plan.json").exists(), reason="Awaiting the stock receipt"
)
def test_locked(lab):
    q = lab.locked(digest(lab.PLAN))
    gears, roster = lab.drawings()
    assert roster == q["roster"] and lab.fixtures(gears) == q["fields"]
    for k, body in gears.items():
        current = lab.spring(body)["stiffness_A2"]
        assert current == pytest.approx(q["spring"][k]["stiffness_A2"], rel=1e-9)


@pytest.mark.skipif(not Path("reports/opposed-loads.json").exists(), reason="Awaiting both passes")
def test_recovered(lab):
    sha = digest(lab.PLAN)
    q = lab.locked(sha)
    scores = lab.scores(q, sha, lab.archive(lab.RAW, None, False))
    assert scores == json.loads(lab.OUT.read_bytes())
    assert scores["loaded"]["tests"] == 40
    for d in scores["gears"].values():
        assert d["main"]["tests"] == 8
