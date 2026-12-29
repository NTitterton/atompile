"""Localized torque checks separate reach, signed return, energy and contacts."""

import math
from copy import deepcopy

import pytest

from atompile import rim_arcs as arc


def row(load):
    shift = math.radians(load * 0.03 / 1000)
    energy = 0.5 * shift * load / arc.flex.EV_TO_PN_NM
    record = dict(
        nominal_pN_nm=load,
        shift=shift,
        axial_pN_nm=float(load),
        energy_eV=energy,
        solver=dict(refine=dict(finish="tolerance")),
        contacts=dict(inner=0, lost_bonds=0),
    )
    audit = dict(delta_eV=0.0, delta_eV_A=0.0, shift=shift, axial_pN_nm=float(load))
    return dict(failure=None, record=record, audit=audit)


def probe(load):
    held = row(load)
    end = row(0)
    end["audit"].update(
        loaded_shift=held["record"]["shift"],
        change_eV=0.0,
        release_drop_eV=held["record"]["energy_eV"],
        unloaded={k: dict(maximum_A=0.0001) for k in ("C", "H")},
    )
    return dict(**held, release=end)


@pytest.fixture
def body():
    return dict(zero=row(0), loads={f"{i}.{u}": probe(u) for i in range(8) for u in arc.LOADS})


def test_ideal(body):
    out = arc.report({name: deepcopy(body) for name in arc.BODIES}, {})
    for k in arc.BODIES:
        d = out["grades"][k]
        assert d["passed"] and d["passing"] == d["recovery"] == d["band"] == 8
        assert d["summary"]["500"]["minimum_mdeg"] == pytest.approx(15)
        assert d["summary"]["1000"]["minimum_mdeg"] == pytest.approx(30)
        assert d["summary"]["1000"]["returns"] == 16
    assert out["secant_change"]["parent"]["0"]["1000"] == 0


def test_stops(body):
    stopped = dict(failure="stopped", record=None, audit=None)
    body["loads"]["0.-500"] = dict(**stopped, release=None)
    body["loads"]["2.1000"] = dict(**stopped, release=None)
    body["loads"]["3.-1000"]["release"] = stopped
    body["loads"]["4.1000"]["record"]["contacts"]["lost_bonds"] = 2
    body["loads"]["5.-1000"]["release"]["audit"]["unloaded"]["H"]["maximum_A"] = 0.012
    x = arc.judge(body, {})
    assert x["passing"] == 4 and x["recovery"] == 4 and x["band"] == 6
    assert x["arcs"]["0"]["passed"]
    assert x["arcs"]["0"]["stiffness"] is None
    assert x["summary"]["1000"]["status"] == dict(stopped=1, resolved=14, damaged=1)
    assert x["summary"]["500"]["valid"] == 15
    assert x["summary"]["1000"]["returns"] == 12


def test_zero_and_release(body):
    current = body["loads"]["1.-1000"]
    end = current["release"]
    end["audit"]["change_eV"] = 0.00002
    with pytest.raises(ValueError):
        arc.judge(body, {})
    end["record"]["energy_eV"] = 0.00002
    end["audit"]["release_drop_eV"] -= 0.00002
    assert arc.judge(body, {})["passing"] == 7
    body["zero"]["record"]["solver"]["refine"]["finish"] = "limit"
    assert arc.judge(body, {})["passing"] == 0
    body["loads"].pop("6.500")
    with pytest.raises(ValueError):
        arc.judge(body, {})


def test_reject_changed_input(body):
    entry = body["loads"]["3.1000"]
    with pytest.raises(ValueError, match="Different load"):
        arc.decision(body["zero"]["record"], True, entry, -1000, {})
    entry["release"] = None
    with pytest.raises(ValueError, match="assignment"):
        arc.judge(body, {})
    with pytest.raises(ValueError, match="drawing"):
        arc.report({}, {})
