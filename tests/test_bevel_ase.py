"""Keep raw force labels at all 10,092 sites, independent of any motion restraints."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from test_bevel_force_dataset import predicted
from test_launch_data import small

from atompile.ase import iter_bevel_forces, iter_bevel_motion
from atompile.fetch import digest
from atompile.release import Package
from atompile.snapshot import Snapshot
from nanollm.bevel import launch_data, relaxed

pytest.importorskip("ase")
from ase import units  # noqa: E402
from ase.io import read, write  # noqa: E402


def test_motion_clock_and_units(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    check = importlib.import_module("check_launch")
    cfg = check.experiment.settings()
    cfg["duty"].update(duration_ps=0.002, checkpoint_ps=0.001)
    cfg["heating"].update(duration_ps=0.002)
    pkg = Package(tmp_path / "snapshot")
    check.package.store(pkg, "sites", launch_data.reference()[0])
    keep = small(check, cfg, tmp_path / "raw", pkg)
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    for j, _, final, _ in keep:
        first, middle, last = iter_bevel_motion(db, j.name)
        assert first.info["time_ps"] == 0 and last.info["time_ps"] == 0.002
        assert middle.info["step"] == j.count
        assert last.info["manifest_sha256"] == db.sha256
        assert not last.pbc.any() and not last.constraints
        assert last.arrays["rim"].sum() == 960
        assert last.arrays["fixed"].sum() == 112
        assert last.arrays["motor"].sum() == last.arrays["load"].sum() == 435
        np.testing.assert_array_equal(last.positions, final.x)
        np.testing.assert_array_equal(last.get_forces(), final.f)
        np.testing.assert_allclose(
            last.get_velocities() * (1000 * units.fs), final.v, atol=1e-12, rtol=1e-15
        )
        assert last.get_potential_energy() == final.potential
        path = tmp_path / f"{j.name}.extxyz"
        write(path, last)
        restored = read(path)
        np.testing.assert_array_equal(restored.arrays["component"], last.arrays["component"])
        np.testing.assert_array_equal(restored.arrays["motor"], last.arrays["motor"])
        np.testing.assert_allclose(restored.get_forces(), final.f, atol=6e-9, rtol=0)
        np.testing.assert_allclose(
            restored.get_velocities(), last.get_velocities(), rtol=0, atol=6e-9
        )
    with pytest.raises(ValueError, match="Select member"):
        next(iter_bevel_forces(db, member=0))


def test_prediction_is_an_alternative_label(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    p = importlib.import_module("bevel_force_package")
    pkg = Package(tmp_path / "snapshot")
    p.store(pkg, "sites", relaxed.reference()[0])
    cases = [predicted(i) for i in (1, 2)]
    p.chunk(pkg, 0, cases)
    card = tmp_path / "test.md"
    card.write_text("# Test\n\n{{COUNTS}}")
    pkg.finish(card, "Test", "states", {})
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    (baseline,) = iter_bevel_forces(db, offset=1, take=1)
    np.testing.assert_array_equal(baseline.get_forces(), cases[1].frame.forces)
    assert "member" not in baseline.info and baseline.info["force_model"] == "AIREBO"
    for i in range(4):
        (alt,) = iter_bevel_forces(db, member=i, offset=1, take=1)
        assert alt.info["member"] == i and not alt.constraints
        assert alt.info["state_id"] == baseline.info["state_id"]
        np.testing.assert_array_equal(alt.positions, baseline.positions)
        np.testing.assert_array_equal(alt.get_forces(), cases[1].forces[i])
        assert alt.get_potential_energy() == cases[1].energy[i]
        np.testing.assert_array_equal(alt.get_charges(), cases[1].charges[i])
        assert alt.arrays["fixed_tubes"].sum() > alt.arrays["fixed_anchors"].sum()
        assert "energy_ev" not in alt.info
    for bad in (-1, 4, True, 2.0):
        with pytest.raises(ValueError, match="Select member"):
            next(iter_bevel_forces(db, member=bad))


def test_reject_mixed_sites(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    p = importlib.import_module("bevel_force_package")
    pkg = Package(tmp_path / "snapshot")
    table = relaxed.reference()[0]
    p.store(pkg, "sites", table.take(list(reversed(range(len(table))))))
    card = tmp_path / "test.md"
    card.write_text("# Test\n\n{{COUNTS}}")
    pkg.finish(card, "Test", "sites", {})
    db = Snapshot(pkg.path, sha256=digest(pkg.path / "manifest.json"))
    with pytest.raises(ValueError, match="site order"):
        next(iter_bevel_forces(db))
