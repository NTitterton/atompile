"""Preserve the zero, independent signed branches and missing releases."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import rim_responses as r
from nanollm.workshop import response_points as c


def test_schedules():
    whole = dict(
        fixture="rigid",
        study="travel",
        arcs=[],
        failure="stop",
        saved=3,
        planned=9,
        stops_json="{}",
    )
    assert r.selected(whole) == [("0", None, 0, None), ("1", None, 1000, "0"), ("2", None, 0, "1")]
    for bad in [dict(failure=None), dict(saved=9), dict(arcs=[0]), dict(saved=None)]:
        with pytest.raises(ValueError):
            r.selected(dict(whole, **bad))
    old = dict(
        fixture="local",
        study="direct",
        arcs=[1, 5],
        failure=None,
        saved=17,
        planned=17,
        stops_json="{}",
    )
    assert r.selected(old)[3:5] == [("1.-500", 1, -500, "zero"), ("1.-500.off", 1, 0, "1.-500")]
    assert r.selected(dict(old, failure="stop", saved=0)) == []
    for updates in [
        dict(arcs=[1, 5, 7]),
        dict(arcs=[1, 6]),
        dict(arcs=[True, 5]),
        dict(saved=16),
        dict(stops_json='{"1.500":"bad"}', saved=15),
        dict(study="unknown"),
    ]:
        with pytest.raises(ValueError):
            r.selected(dict(old, **updates))
    panel = dict(
        old,
        study="arcs",
        id="reinforced",
        arcs=list(range(8)),
        saved=62,
        planned=65,
        stops_json='{"3.500":"limit","7.1000.off":"limit"}',
    )
    got = {k for k, *_ in r.selected(panel)}
    assert len(got) == 62
    assert not {"3.500", "3.500.off", "7.1000.off"} & got and "7.1000" in got
    assert r.selected(dict(panel, saved=0, stops_json='{"zero":"limit"}')) == []
    with pytest.raises(ValueError):
        r.selected(dict(panel, stops_json='{"3.500":"limit","3.500.off":"unknown"}'))


def sample(rotor, arc, torque):
    z, x = rotor["atomic_numbers"], rotor["positions_angstrom"]
    _, f = r.e.free_states.field(z, x, arc)
    applied = f * (torque / r.e.EV_TO_PN_NM)
    data = np.column_stack((x, -applied)).astype("<f8")
    raw = data.tobytes()
    record = dict(
        nominal_pN_nm=torque,
        energy_eV=0.0,
        axial_pN_nm=torque,
        shift=0.0,
        max_departure_A=0.0,
        max_relaxation_A=0.0,
        free_norm_eV_A=0.0,
        internal_net_eV_A=np.linalg.norm(applied.sum(0)).item(),
        internal_moment_eV=abs(torque) / r.e.EV_TO_PN_NM,
        balance_eV_A=np.linalg.norm(applied.sum(0)).item(),
        moment_error_pN_nm=abs(torque),
        fresh_eV=0.0,
        fresh_force_eV_A=0.0,
        external_force_pN=(applied.sum(0) * 10 * r.e.EV_TO_PN_NM).tolist(),
        contacts=dict(inner=0, lost_bonds=0),
        solver=dict(refine=dict(finish="tolerance")),
        state_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return data, record


def case():
    rotor = dict(
        id="x",
        atomic_numbers=np.array([6, 1, 6, 6]),
        positions_angstrom=np.array([[0.0, 0, 0], [1.0, 1.0, 0], [42.0, 1.0, 0], [-42.0, -1.0, 0]]),
    )
    t = dict(
        study="direct",
        fixture="local",
        id="x",
        arcs=[0, 4],
        sites=4,
        saved=17,
        planned=17,
        stops_json="{}",
        failure=None,
    )
    records, states = [], []
    base = prior = None
    for i, (tag, arc, torque, start) in enumerate(r.selected(t)):
        data, row = sample(rotor, arc, torque)
        value = c.p.sample("x", i, (tag, arc, torque), row)
        proof = None
        if tag == "zero":
            base = data, row
        elif tag.endswith(".off"):
            proof = r.rim_recovery.contrast(
                rotor["atomic_numbers"],
                rotor["positions_angstrom"],
                arc,
                base[0],
                prior[0],
                data,
                base[1],
                prior[1],
                row,
            )
            proof.update(delta_eV=0.0, delta_eV_A=0.0)
        else:
            prior = data, row
        records.append(dict(**value, start=start, audit_json=json.dumps(proof) if proof else None))
        states.append(
            dict(
                id="x",
                index=i,
                state_sha256=row["state_sha256"],
                positions_angstrom=data[:, :3].tolist(),
                forces_eV_A=data[:, 3:].tolist(),
            )
        )
    return t, rotor, records, states


def test_recovery(monkeypatch):
    t, rotor, records, states = case()
    all_points = list(r.checked(t, rotor, records, states))
    assert len(all_points) == 17
    grades = r.grade(t, records, c.settings())
    assert len(grades) == 8 and all(v["passes"] == [True] * 3 for v in grades.values())
    monkeypatch.setattr(r, "points", lambda *args, **kw: iter(all_points))
    seen = list(r.releases(None, t))
    assert len(seen) == 8
    for base, loaded, end in seen:
        assert base.record["step"] == "zero" and end.record["start"] == loaded.record["step"]
        assert end.diagnostics["released_shift"] == 0.0
    with pytest.raises(ValueError):
        list(r.releases(None, dict(t, study="reinforce")))
    with pytest.raises(ValueError):
        list(r.checked(t, rotor, records, states[:-1]))


def test_reject_reordered():
    t, rotor, records, states = case()
    for changes in (
        dict(start="zero"),
        dict(index=True),
        dict(audit_json=None),
        dict(id="other"),
        dict(torque_pN_nm=500),
        dict(sector=4),
    ):
        bad = deepcopy(records)
        bad[2].update(changes)
        with pytest.raises(ValueError):
            list(r.checked(t, rotor, bad, states))
    for field in ("change_eV", "released_shift", "loaded_shift"):
        bad = deepcopy(records)
        proof = json.loads(bad[2]["audit_json"])
        proof[field] += 0.01
        bad[2]["audit_json"] = json.dumps(proof)
        with pytest.raises(ValueError):
            list(r.checked(t, rotor, bad, states))
    states[1]["forces_eV_A"][3][0] = 5
    with pytest.raises(ValueError):
        list(r.checked(t, rotor, records, states))


def test_travel_limit():
    data = c.p.report("reinforce-loads")["trials"]
    settings = c.settings()["compliance"]
    count = 0
    for tr in data.values():
        readings = tr["readings"]
        a, b = [r.cycle(readings, settings, tr["failure"], flag) for flag in (False, True)]
        count += len(a["invalid"]) - len(b["invalid"])
        assert a["failed"] == b["failed"]
        if tr["failure"]:
            assert a == b and a["status"] == "unresolved"
    assert count > 0
