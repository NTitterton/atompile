"""Fixed-angle controls should preserve all sites, source clamps and net force signs."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from nanollm.bevel import contact, dynamics, elastic, geometry
from nanollm.gears import stationary
from nanollm.lammps import Simulator


def example():
    return dynamics.Design(geometry.Mount(1.375, 1.375, 0), input_tube=2 / 32)


def test_supports():
    a = elastic.restraints("anchors")
    b = elastic.restraints("tubes")
    assert (a.sum(), b.sum()) == (982, 1374)
    assert not a.flags.writeable and np.all(~a | b)
    assert np.array_equal(a[504:], b[504:])
    with pytest.raises(ValueError):
        elastic.restraints("free")


def test_pose_reactions():
    body = geometry.assembly()
    design = example()
    xyz = design.positions()
    report = elastic.inspect(xyz, 0.62)
    assert not report["excluded"]
    assert report["edges"]["extra_hh"] == 36
    assert report["edges"]["lost"] == report["edges"]["inter_piece"] == 0
    exact = contact.oracle(body, design.mount, 0, 0)
    np.testing.assert_allclose(
        report["links"]["mesh"]["lj_nn"], exact[1:4] * dynamics.NN, atol=2e-8
    )
    z = design.positions(0.05, -0.01)
    shift = elastic.distortion(xyz, z, design)
    for r, angle in zip(shift["rims"], (0.05, -0.01), strict=True):
        assert r["angle_rad"] == pytest.approx(angle, abs=1e-9)
    broken = xyz.copy()
    ii, jj = body.drive.gear_ids[0], body.output.gear_ids[0]
    broken[ii] = broken[jj] + [0, 0, 1.45]
    bad = elastic.inspect(broken, 0.62)
    assert {"rebo_contact", "lost_edge", "overlap"} <= set(bad["excluded"])


def test_peak_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    study = importlib.import_module("bevel_peaks")
    cfg, base = study.settings()
    tasks = list(study.agenda(cfg, base))
    assert study.plan(tasks)["count"] == 129
    assert all(r["trial"]["dt"] == 0.005 and r["trial"]["cold"] == (s == "cold") for s, r in tasks)
    assert tasks[-1][1]["violations"] == ["mesh"]
    keys = [(s, r["case"], r["index"], r["trial"]["load"] > 0) for s, r in tasks]
    assert len(set(keys)) == 129
    if study.REPORT.is_file():
        study.review(base, tasks)


@pytest.mark.skipif(not stationary.SHARED.exists(), reason="Requires the serial LAMMPS library")
def test_unrelaxed_force():
    design = example()
    x = design.positions()
    contacts = elastic.inspect(x, 0.62)
    try:
        sim = Simulator.local()
    except FileNotFoundError:
        pytest.skip("Set NANOLLM_LMP and NANOLLM_CH to run the AIREBO check")
    _, f = elastic.reload(sim, x, 20250722)
    reaction = elastic.reaction(x, f, design, contacts)
    assert reaction["imbalance_nn"] < 1e-7
    assert max(reaction["lj_error_nn"].values()) < 1e-5


def test_replay_rows(monkeypatch):
    """An early exclusion still belongs to the grid, and a moving clamp is invalid."""
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    run = importlib.import_module("bevel_relax")
    cfg, base = run.peaks.settings()
    frame = dict(key=dict(case=0, source=1280), alpha=0.0, beta=0.0)
    tasks = list(run.jobs(cfg, [frame]))
    assert len(tasks) == 6
    assert len({(t["index"], t["mode"]) for t in tasks}) == 6
    task = tasks[2]
    cfg["replay"]["min_r_over_sigma"] = 1.0
    row, fields = run.calculate(cfg, base, task, frame)
    assert "initial_overlap" in row["excluded"]
    assert run.replay(cfg, base, frame, task, row, fields) == row
    fields["start"][0, 1] += 0.001
    with pytest.raises(ValueError, match="excluded pose"):
        run.replay(cfg, base, frame, task, row, fields)
    cfg["replay"]["min_r_over_sigma"] = 0.62
    spec, d, x = run.initial(cfg, base, task, frame)
    y = x.copy()
    y[elastic.restraints(task["mode"]), 0] += 0.01
    arrays = dict(start=x, relaxed=y, force=x, final_force=x, history=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="movement"):
        run.audit(cfg, spec, d, x, {"solver": {}}, arrays)


def test_angles_and_signs_stay_together(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    result = importlib.import_module("bevel_flex_results")
    cfg, _ = result.relax.peaks.settings()
    cfg["poses"]["cases"] = 2
    frames = [
        dict(key=dict(case=case, stage="testing", source=index, direction=sign))
        for case in range(2)
        for sign in (1, -1)
        for index in (1280, 1858)
    ]
    rows = []
    for j in result.relax.jobs(cfg, frames):
        info = frames[j["peak"]]["key"]
        design = {1280: 2, 1858: 1, 1856: 1}[j["index"]]
        peak = 4 if info["source"] == 1858 else 1
        obs = dict(mesh_nn=design + peak, piece_nn=[1.0, 2.0, 3.0, 4.0], torque_pn_nm=[-9.0, 8.0])
        rows.append(dict(job=j, pose=info, rigid=obs, settled=obs, excluded=[]))

    def compare(key):
        return result.matching(rows, cfg, "anchors", key)["settled"]["mesh_nn"]

    first = compare("matched")
    assert first["cases"] == [0, 1] and first["interval"] == [-1.0, -1.0]
    assert first["comparisons_per_case"] == 4
    assert compare("own")["interval"] == [2.0, 2.0]
    assert compare("tube")["interval"] == [0.0, 0.0]
    rows[0]["excluded"] = ["lost_edge"]
    assert compare("matched")["cases"] == [1]
    assert compare("tube")["cases"] == [0, 1]
    with pytest.raises(ValueError, match="Repeated"):
        result.matching(rows + rows, cfg, "anchors", "own")
