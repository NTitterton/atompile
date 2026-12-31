"""Compressed forces, correlations and missing cases in the prepared contact reader."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from atompile import prepared_contacts as api
from nanollm.workshop import prepared_archive as ar
from scripts.workshop import contact_preparation as run


@pytest.fixture(scope="module")
def data():
    meshes = run.peaks.study.seats.prepare(False).meshes
    drawings = ar.original.rotors(meshes)
    shapes = {q["id"]: api.held.rotor(q) for q in drawings.to_pylist()}
    batch = run.store.read(run.earlier.ATOMS, run.earlier.LIMIT)
    table = ar.controls(shapes, batch)
    rules = json.loads(run.earlier.CFG.read_bytes())
    control, points = api.test.bend.reference(shapes, batch, rules)
    assert not control["issues"]
    return (shapes, points), batch, table


def test_isolated_atoms(data):
    refs, batch, table = data
    db = SimpleNamespace(batches=lambda name, split: table.to_batches())
    assert list(api.isolated(db)) == batch
    assert len(refs[1]) == 4
    values = table.to_pylist()
    values[1]["forces_eV_A"][0][2] += 0.5
    table = ar.pa.Table.from_pylist(values, schema=ar.CONTROL)
    with pytest.raises(ValueError, match="isolated"):
        list(api.isolated(db))


@pytest.mark.parametrize("key", ("frozen", "relaxed"))
def test_pose(data, key):
    refs, _, _ = data
    row = dict(
        id=0,
        peak_id=0,
        source=api.test.PRIMARY,
        drawing=api.test.PRIMARY,
        driver_rad=0.13,
        follower_rad=-0.09,
        direction="test",
        position=0,
        alignment="test",
        B_flags=[],
        D_flags=["example"],
    )
    frame = api.held.place(refs[0], row)
    start = api.test.bend.pose(refs[1], row)
    x = start.copy()
    if key == "relaxed":
        x[np.flatnonzero(~frame.driver.hub)[0], 0] += 1e-5
    f = np.arange(x.size).reshape(x.shape) * 1e-10
    values = ar.original.atomic(0, key, row["drawing"], 0.5, ar.sim.pair.encode(x, f))
    pin = values["state_sha256"]
    props = api.test.force.evaluate(frame, x, f)
    record = dict(state=pin, energy_eV=0.5, start=props, final=props)
    row.update(
        {key + "_row": 0, key + "_sha256": pin, key + "_eV": 0.5},
        frozen_json=ar.encoded(dict(reading=record)),
        path_json=ar.encoded(dict(answer=record)),
    )
    sample = api.restore(refs, row, key, values)
    assert not sample.values.flags.writeable
    assert sample.row["valid"] == (key == "frozen")
    np.testing.assert_array_equal(sample.values[:, 3:], f)
    np.testing.assert_array_equal(sample.initial, start)
    with pytest.raises(ValueError, match="Mismatched"):
        api.restore(refs, row, key, dict(values, id=1))
    with pytest.raises(ValueError, match="atom state"):
        api.restore(refs, row, key, dict(values, forces_eV_A=-f))
    with pytest.raises(ValueError, match="Moved"):
        api.restore(refs, dict(row, driver_rad=0), key, values)
    pytest.importorskip("ase")
    atom = sample.ase()
    assert atom.get_potential_energy() == 0.5
    np.testing.assert_array_equal(atom.get_forces(), f)
    np.testing.assert_array_equal(atom.arrays["drawing"], frame.initial)
    np.testing.assert_array_equal(atom.arrays["reference"], start)
    assert atom.info["comparison"] == ("B" if key == "frozen" else "D")


@pytest.mark.parametrize(
    ("key", "scheduled", "attempted", "expected"),
    [
        ("frozen", True, False, "Excluded"),
        ("relaxed", False, False, "Outside"),
        ("relaxed", True, False, "Ineligible"),
        ("relaxed", True, True, "stopped"),
        ("original", True, True, "Choose"),
    ],
)
def test_no_pose(key, scheduled, attempted, expected):
    row = dict(D_scheduled=scheduled, D_attempted=attempted, frozen_row=None, relaxed_row=None)
    with pytest.raises(ValueError, match=expected):
        api.offset(row, key)


def test_identifiers():
    for i in (True, -1, "0", 256, 1.5):
        with pytest.raises(ValueError, match="trial"):
            api.read(None, i)
    with pytest.raises(ValueError, match="Choose"):
        next(api.states(None, "C"))
    with pytest.raises(ValueError, match="digest"):
        api.evidence(sha256="bad")
