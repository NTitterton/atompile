"""The portable installation table must be sufficient to rebuild the full mesh."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from atompile import shaft
from nanollm.gears import backdrive as b
from nanollm.gears import parts, reversing
from nanollm.geometry import Atoms


@pytest.mark.parametrize("driver", ["S8", "S16"])
@pytest.mark.parametrize(
    "flipped,stagger", [(False, None), (False, 0.0), (False, 0.32), (True, 0.6)]
)
def test_recover_both_axes_and_each_bond(monkeypatch, driver, flipped, stagger):
    data = {}

    def body(name, n, edit):
        z = np.array([6, 1, 6, 1])
        xyz = np.array([[3.5, 1.3, -2.1], [3.6, 2.0, -2.1], [-3.8, 2.0, -0.6], [-4.2, 2.3, -0.7]])
        edges = np.array([[0, 1], [2, 3]])
        data[name, edit] = dict(positions_angstrom=xyz, atomic_numbers=z, edges=edges)
        return parts.Rotor(name, n, Atoms(z, xyz), edges, "fixture")

    base = parts.Mesh(body("S8", 8, 53), body("S16", 16, 59))
    p = b.Program(53, 59, 82.0, -5.0, 13, stagger)
    t = b.Trial(driver, 450, 65, ds=0.04, dz=0.42, start=6.46)
    monkeypatch.setattr(b, "bodies", lambda _: base)
    mesh, mount = reversing.placement(p, t, flipped)
    phase = -0.13
    row = dict(
        trial_id="a",
        split="diagnostic",
        steps=1,
        transforms=list(shaft.frames(p, t, flipped)),
        initial_phase_teeth=phase,
        initial_angles_rad=mesh.poses(0, phase, mount.span, mount.axial)[:2],
        span_angstrom=mount.span,
        axial_angstrom=mount.axial,
    )
    motion = np.zeros((2, 10))
    motion[1, 1:3] = [-4.1, 17.2]
    shaft.compare(row, data, mesh, mount, motion)
    with pytest.raises(ValueError, match="installation"):
        shaft.reconstruct(row, data, dict(split="diagnostic", trial_id="b", step=0))
    row["transforms"][-1]["translation_angstrom"][2] += 1
    with pytest.raises(ValueError, match="coordinates"):
        shaft.compare(row, data, mesh, mount)


def test_load_table_preserves_signed_components_even_at_zero_net(tmp_path, monkeypatch):
    monkeypatch.setattr(shaft, "CASES", {"a": None})
    v = np.array([[[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], [[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]])
    m = np.zeros((2, 10))
    m[:, 9] = np.linalg.norm(v.sum(1), axis=1)
    np.save(tmp_path / "motion.npy", m)
    np.save(tmp_path / "track_forces_nn.npy", v)
    record = dict(
        simulation={"steps": 1},
        composition={"tracks": 2},
        files={"motion.npy": shaft.array_hash(m)},
        source={"plane_sha256": shaft.array_hash(v)},
    )

    def check(rows):
        table = pa.Table.from_pylist(rows, schema=shaft.TRACE)
        shaft.verify_samples(table, {"a": record})

    rows = list(shaft.samples(tmp_path, "a"))
    check(rows)
    with pytest.raises(ValueError, match="order"):
        check(rows[::-1])
    rows[0]["lower_nn"], rows[0]["upper_nn"] = rows[0]["upper_nn"], rows[0]["lower_nn"]
    with pytest.raises(ValueError, match="forces"):
        check(rows)


def test_fixed_archive_checks_out():
    expected = shaft.reversing.read(shaft.reversing.REPORT)
    rows = list(
        shaft.panel(
            shaft.ARCHIVE,
            shaft.reversing.REPORT,
            shaft.reversing.read(Path("reports/backdrive-screen.json"))["protocol"]["cad"],
        )
    )
    assert len(rows) == expected["trials"] == 480
    assert sum(r["steps"] for r in rows) == expected["steps"]
    assert all(len(r["transforms"]) == (2 if r["variant"] == "single" else 4) for r in rows)
    pairs = {r["trial_id"] for r in rows}
    assert len(pairs) == len(rows)
