"""Check the public fixed-hub API at a known peak with arbitrary internal forces."""

from __future__ import annotations

import json
from copy import deepcopy

import numpy as np
import pytest

from atompile import held_peaks as m
from nanollm.workshop import peak_archive as ar
from scripts.workshop import peak_contacts as runner


def sample(i):
    event = json.loads(runner.PLAN.read_bytes())["peaks"][i // 2]
    raw = dict(
        key=list(m.score.poses()[i]),
        event=m.score.stamp(event),
        stop="test",
        state=None,
        flags=["stop"],
    )
    row = m.entry(i, event, raw, 0)
    row.update(measurement_json=json.dumps(raw), peak_json=json.dumps(event))
    return row, event, raw


@pytest.fixture(scope="module")
def drawing():
    meshes = runner.study.seats.prepare(False).meshes
    parts = ar.rotors(meshes).to_pylist()
    return meshes, parts, {q["id"]: m.rotor(q) for q in parts}


@pytest.mark.parametrize("i", [0, 33, 170, 255])
def test_geometry(i, drawing):
    row, event, _ = sample(i)
    meshes, _, shapes = drawing
    frame = m.place(shapes, row)
    ref = runner.work.body(meshes[row["drawing"]], event)
    np.testing.assert_allclose(frame.initial, ref.positions(ref.zeros()), atol=3e-12, rtol=0)
    np.testing.assert_array_equal(ref.hub, np.r_[frame.driver.hub, frame.follower.hub])
    assert int(ref.hub.sum()) == 2584
    assert frame.bonds.max() < len(frame.z)
    assert frame.bonds[len(frame.driver.bonds) :].min() >= 4518
    assert len(frame.z) == (15114 if i % 2 else 14645)


def test_changed_hub_or_bond(drawing):
    _, parts, _ = drawing
    for key in ("anchors", "bond_index", "atomic_numbers"):
        p = deepcopy(parts[1])
        p[key].pop()
        with pytest.raises(ValueError):
            m.rotor(p)


def test_missing_is_explicit():
    row, event, raw = sample(33)
    assert not row["valid"] and row["held_nN"] is None and row["flags"] == ["stop"]
    assert row["relaxed_row"] is None and m.offset(row, "initial") == 33
    with pytest.raises(ValueError, match="stopped"):
        m.offset(row, "relaxed")
    with pytest.raises(ValueError, match="Choose"):
        m.offset(row, "other")
    with pytest.raises(ValueError, match="Different"):
        m.entry(32, event, raw, 5)
    for i in (True, 256, -1):
        with pytest.raises(ValueError):
            m.read(None, i)
    with pytest.raises(ValueError, match="Invalid trial"):
        m.entry(33, event, raw, 34)


def test_round_trip_and_misjoins(drawing):
    meshes, _, shapes = drawing
    row, event, _ = sample(33)
    frame = runner.work.body(meshes[row["drawing"]], event)
    x = frame.positions(frame.zeros())
    f = np.arange(x.size).reshape(x.shape) * 1e-8
    state = ar.atomic(33, "initial", row["drawing"], 0.125, ar.sim.pair.encode(x, f))
    row.update(initial_sha256=state["state_sha256"], initial_energy_eV=0.125)
    obj = m.restore(shapes, row, "initial", state)
    assert not obj.values.flags.writeable
    np.testing.assert_array_equal(obj.values[:, :3], x)
    np.testing.assert_array_equal(obj.values[:, 3:], f)
    assert abs(obj.analysis["contact"]["support_nN"] - row["rigid_nN"]) < 1e-8
    with pytest.raises(ValueError, match="Mismatched"):
        m.restore(shapes, row, "initial", dict(state, id=34))
    with pytest.raises(ValueError, match="energy"):
        m.restore(shapes, row, "initial", dict(state, energy_eV=-1))
    with pytest.raises(ValueError, match="atom state"):
        m.restore(shapes, row, "initial", dict(state, positions_angstrom=f))
    with pytest.raises(ValueError, match="Moved"):
        m.restore(shapes, dict(row, driver_rad=0), "initial", state)
    pytest.importorskip("ase")
    atom = obj.ase()
    assert atom.get_potential_energy() == 0.125 and not atom.pbc.any()
    np.testing.assert_array_equal(atom.get_forces(), f)
    assert atom.arrays["site"][4518] == 0 and atom.arrays["component"][4518] == 1
    assert atom.arrays["hub"].sum() == 2584 and atom.info["valid"] is False
    assert atom.info["stage"] == "initial" and atom.info["flags"] == "stop"
