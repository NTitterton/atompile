"""ASE is optional. The reader must retain site order and distinguish absent labels."""

import numpy as np
import pyarrow as pa
import pytest
from test_carbon import frame, views

from atompile import carbon, stream
from atompile.ase import iter_atoms

pytest.importorskip("ase")
from ase.calculators.calculator import PropertyNotImplementedError  # noqa: E402
from ase.io import read, write  # noqa: E402


def combined(*rows, role="pool"):
    data, loc, _ = views(rows, role)
    return stream.join(data, loc, None)


def test_force_only_and_missing_values():
    a = frame([6, 1], periodic=True)
    a.update(cell_angstrom=[[9, 0, 0], [2, 12, 0], [0, -1, 13]], movable=[False, True])
    b = frame([6, 6], force=False)
    b.update(energy_ev=0.0)
    c = dict(b, forces_ev_a=None, energy_ev=None)
    forces, energy, unlabeled = iter_atoms([combined(a, b), combined(c)])
    np.testing.assert_array_equal(forces.cell, a["cell_angstrom"])
    np.testing.assert_array_equal(forces.pbc, a["pbc"])
    np.testing.assert_array_equal(forces.get_forces(), a["forces_ev_a"])
    np.testing.assert_array_equal(forces.numbers, a["atomic_numbers"])
    assert forces.info["source"] == "example-pool"
    assert forces.info["force_origin"] == "frame"
    assert not forces.constraints
    with pytest.raises(PropertyNotImplementedError):
        forces.get_potential_energy()
    with pytest.raises(PropertyNotImplementedError):
        forces.get_stress()
    assert energy.get_potential_energy() == 0
    with pytest.raises(PropertyNotImplementedError):
        energy.get_forces()
    assert unlabeled.calc is None
    forces.positions[0, 0] += 0.125
    with pytest.raises(PropertyNotImplementedError):
        forces.get_forces()


def test_carbon_audit_and_trajectory(tmp_path):
    batch = combined(frame([6, 1]), frame([6, 6], x=2), role="audit")
    samples = list(iter_atoms([carbon.annotate(batch, "audit")]))
    path = tmp_path / "carbon.traj"
    write(path, samples)
    for row, atoms in zip(batch.to_pylist(), read(path, ":"), strict=True):
        assert atoms.info["split"] == "audit"
        assert atoms.info["geometry_sha256"] == row["geometry_sha256"]
        assert atoms.info["frame_row"] == row["frame_row"]
        np.testing.assert_array_equal(atoms.positions, row["positions_angstrom"])
        np.testing.assert_array_equal(atoms.get_forces(), row["forces_ev_a"])
        assert atoms.get_potential_energy() == row["energy_ev"]


def test_requires_complete_batches_and_aligned_ani():
    raw, _, _ = views([frame([6, 1])], "pool")
    with pytest.raises(ValueError, match="frame_batches"):
        list(iter_atoms([raw]))
    data = combined(frame([6, 1]))
    row = dict(data.to_pylist()[0], source="ani2x")
    with pytest.raises(ValueError, match="provenance"):
        list(iter_atoms([pa.RecordBatch.from_pylist([row], schema=stream.SCHEMA)]))
    row.update(force_origin="ani_reference", force_discrepancy=True)
    aligned = pa.RecordBatch.from_pylist([row], schema=stream.SCHEMA)
    (sample,) = iter_atoms([aligned.slice(0, 0), aligned])
    assert sample.info["force_discrepancy"] is True
    np.testing.assert_array_equal(sample.get_forces(), row["forces_ev_a"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("geometry_sha256", "0" * 64),
        ("positions_angstrom", [[0, 0, 0], [0, 0, 1]]),
        ("composition_split", "other"),
        ("force_origin", "ani_reference"),
        ("forces_ev_a", [[0, 0, 0]]),
        ("forces_ev_a", [[np.inf, 0, 0], [0, 1, 0]]),
        ("energy_ev", np.nan),
    ],
)
def test_refuse_invalid_inputs(field, value):
    row = combined(frame([6, 1])).to_pylist()[0]
    row[field] = value
    with pytest.raises(ValueError):
        list(iter_atoms([pa.RecordBatch.from_pylist([row], schema=stream.SCHEMA)]))
