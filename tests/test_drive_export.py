"""Recover the assigned shafts, load and individual contact histories from a portable pair."""

from dataclasses import asdict

import numpy as np
import pytest

from atompile.fetch import atomic_json, digest
from nanollm.cli import parser
from nanollm.gears import backdrive as b
from nanollm.gears import drive_export as export
from nanollm.gears import pair_view, panel, parts


def choose(*args):
    return export.assignment(parser().parse_args(["backdrive", "unused", *args]))


def test_swapped_duties_are_bound_to_the_installation():
    p, t, flipped, info = choose("--case", "0", "--variant", "opposed")
    _, twin, _, _ = choose("--case", "0", "--input", "S8")
    assert flipped and t.input == "S16"
    assert t.swap() == twin
    export.verify_request(dict(info, flipped=flipped), p, t)
    with pytest.raises(ValueError, match="installation"):
        export.verify_request(dict(info, flipped=flipped, case=1), p, t)
    with pytest.raises(ValueError, match="variant"):
        export.verify_request(dict(info, flipped=False), p, t)
    with pytest.raises(ValueError, match="fixes"):
        choose("--case", "0", "--load", "100")
    with pytest.raises(ValueError, match="either"):
        choose("--mode", "half", "--dt", "0.005")
    with pytest.raises(ValueError):
        choose("--load", "0")


def test_file_request_is_explicit_about_which_side_faces_up(tmp_path):
    path = tmp_path / "program.json"
    p = b.Program(12, 16, 80, 0, 15, 0.3)
    atomic_json(path, dict(flipped=True, program=asdict(p)))
    q, t, flipped, info = choose("--program", path.as_posix(), "--input", "S8", "--mode", "rest")
    assert p == q and flipped and t.cold and t.load == 900 and info["variant"] == "custom"
    for bad in (
        {"flipped": True},
        {"flipped": 1, "program": asdict(p)},
        {"flipped": False, "program": {}},
    ):
        atomic_json(path, bad)
        with pytest.raises(ValueError):
            choose("--program", str(path))


def test_peak_on_one_track_can_exceed_the_total():
    history = np.array([[[1.0, 0, 0], [-1.0, 0, 0]], [[0, 0.1, 0], [0, 0, 0.2]]])
    measurement = export.peaks(history)
    assert measurement["peak_each_nn"] == [1, 1]
    assert measurement["step_each"] == [0, 0]
    assert measurement["peak_sum_of_magnitudes_nn"] == 2
    assert measurement["peak_resultant_nn"] == pytest.approx(0.05**0.5)
    assert measurement["vectors_at_peak_nn"] == history[1].tolist()


@pytest.mark.skipif(
    not parts.REFERENCE.exists()
    or not parts.LIBRARY.exists()
    or not parts.LIBRARY.with_name("_trajectory.so").exists(),
    reason="Compile contacts and load CAD",
)
def test_recover_signed_forces_and_cap_indices(tmp_path):
    folder = tmp_path / "pair"
    p, _, _, _ = choose()
    trial = b.Trial("S8", 900, 50, pitches=1)
    written = export.build(folder, p, trial)
    report, mesh, mount = export.check(folder)
    assert report == written
    assert report["state"] == "loaded"
    assert report["composition"]["atoms"] == 30208
    assert report["composition"]["tracks"] == 2
    assert panel.open_pair(folder)[2] == mount
    entry = pair_view.make_entry(folder, "Staggered")
    assert entry["shaft"]["planes"] == 2
    assert entry["shaft"]["trial"] == asdict(trial)
    assert entry["shaft"]["loads"] == written["source"]["plane_loads"]
    assert entry["files"]["track_forces_nn.npy"] == written["source"]["plane_sha256"]
    assert "track_forces_nn.npy" not in written["files"]
    with pytest.raises(ValueError, match="installation"):
        pair_view.page([entry, dict(entry, shaft={"trial": asdict(trial.swap())})])
    with pytest.raises(FileExistsError):
        export.build(folder, p, trial)
    m = np.load(folder / "motion.npy", allow_pickle=False)
    f = np.load(folder / "track_forces_nn.npy", allow_pickle=False)
    assert f.shape == (len(m), 2, 3)
    poses = np.column_stack((m[:, 1:3], np.full(len(m), mount.span), np.full(len(m), mount.axial)))
    whole = mesh.contacts(poses[::100])[:, 1:4] * export.EV_PER_ANGSTROM_TO_NN
    np.testing.assert_allclose(f[::100].sum(1), whole, atol=1e-7)
    for data, k, value, error in (
        (report["operation"], "pitches", 2, "Inconsistent"),
        (report["source"]["plane_loads"], "step_each", [-1, -1], "peak"),
        (report["driver"], "hydrogen_caps", 0, "cut program"),
    ):
        saved = data[k]
        data[k] = value
        atomic_json(folder / "pair.json", report)
        with pytest.raises(ValueError, match=error):
            export.check(folder)
        data[k] = saved
    geo = folder / "geometry.npz"
    with np.load(geo, allow_pickle=False) as data:
        arrays = dict(data)
    for k in ("source_index", "track_index"):
        arrays[k][0] += 1
        np.savez_compressed(geo, **arrays)
        report["files"][geo.name] = digest(geo)
        atomic_json(folder / "pair.json", report)
        with pytest.raises(ValueError, match="geometry"):
            export.check(folder)
        arrays[k][0] -= 1
