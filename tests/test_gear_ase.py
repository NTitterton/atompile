"""Check tooth indexing, placement and connectivity without loading a neural model."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from atompile.ase import gear_start
from nanollm.rival import archive, drawings, game

pytest.importorskip("ase")
from ase.io import read, write  # noqa: E402


@pytest.fixture(scope="module")
def initial():
    library = drawings.geometry()
    bank = drawings.Drawings.read(*(library[k] for k in ("rotors", "sites", "bonds")))
    parent = game.openings()[1]
    stress = game.Installation(3, 0.2, 0.3, -0.5, -0.7, 0.0)
    mode = dict(pitches=1, dt=0.04)
    with ThreadPoolExecutor(1) as pool:
        groups = game.matches(pool, [parent], [stress], mode)[0]
    rows = list(archive.launches("source-a", 7, parent, stress, groups, mode))
    return parent, stress, bank, rows


def test_measured_pose_is_the_exact_simulator_start(initial, tmp_path):
    parent, stress, bank, rows = initial
    mesh, mount = game.placement(parent, stress)
    for row, trial in zip(rows, stress.trials(), strict=True):
        x, bonds = gear_start(bank, row)
        shape = mesh.poses(
            0,
            mount.clock + row["initial_phase_teeth"],
            mount.span + trial["span_delta"],
            mount.axial + trial["axial_delta"],
        )
        a, b = mesh.place(shape)
        np.testing.assert_array_equal(x.positions, np.vstack((a.xyz, b.xyz)))
        np.testing.assert_array_equal(x.numbers, np.concatenate((a.numbers, b.numbers)))
        np.testing.assert_array_equal(
            bonds, np.vstack([mesh.driver.bonds, len(a) + mesh.follower.bonds])
        )
        assert len(x) == 15792 and len(bonds) == 23880
        assert not x.pbc.any() and x.calc is None and not x.has("momenta")
        assert x.info["register"] == 0 and x.info["clock"] == 13 and x.info["candidate"] == 7
        assert x.arrays["component"][0] == "S8" and x.arrays["component"][len(a)] == "H16"
        assert x.arrays["site"][len(a)] == 0 and x.arrays["site"][len(a) - 1] == len(a) - 1
        assert "credit" not in x.info and "failed" not in x.info
    path = tmp_path / "placed.extxyz"
    write(path, x)
    y = read(path)
    np.testing.assert_allclose(x.positions, y.positions, atol=1e-8)
    np.testing.assert_array_equal(x.arrays["component"], y.arrays["component"])
    np.testing.assert_array_equal(x.arrays["site"], y.arrays["site"])


@pytest.mark.parametrize(
    "change",
    [
        {"status": "unseated"},
        {"start": 4},
        {"clock": 0},
        {"register": 16},
        {"span_angstrom": np.nan},
        {"initial_phase_teeth": None},
        {"case": "unknown"},
        {"status": "unknown"},
        {"driver_cut": 1234},
        {"load_pn_nm": -123},
        {"cold_start": True},
        {"sigma_multiplier": 0.0},
    ],
)
def test_missing_or_inconsistent_installation(initial, change):
    _, _, bank, rows = initial
    with pytest.raises(ValueError):
        gear_start(bank, {**rows[0], **change})
