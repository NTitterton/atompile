"""Read and reconstruct a small end-to-end repair archive without trusting local paths."""

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pytest
from test_rival_evaluation import small as small

from atompile import integrity
from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm.rival import archive, checkpoint, drawings, game, league, results
from nanollm.rival import evaluation as ev
from nanollm.rival import package as pkg


def test_geometry_inventory_and_nominal_poses():
    tables = drawings.geometry()
    view = drawings.Drawings.read(tables["rotors"], tables["sites"], tables["bonds"])
    assert tuple(map(len, tables.values())) == (88, 705616, 1066064)
    for (name, code), rotor in view.parts_by_cut.items():
        expected = game.joint.parts_bank()[drawings.KEYS.index(name)][code].part
        assert np.array_equal(rotor.atoms.xyz, expected.atoms.xyz)
        assert np.array_equal(rotor.bonds, expected.bonds)
    parent = game.openings()[1]
    stress = game.Installation(3, 0.2, 0.3, -0.5, -0.7, 0)
    mode = dict(pitches=1, dt=0.04)
    with ThreadPoolExecutor(1) as pool:
        data = game.matches(pool, [parent], [stress], mode)[0]
    rows = list(archive.launches("a", 1, parent, stress, data, mode))
    assert all(row["start"] == 3 and row["clock"] == 13 for row in rows)
    row = rows[2]
    a, b = view.pose(row)
    mesh, mount = game.placement(parent, stress)
    s = stress.trials()[2]
    reference = mesh.place(
        mesh.poses(
            0,
            mount.clock + data[2]["initial_phase_teeth"],
            mount.span + s["span_delta"],
            mount.axial + s["axial_delta"],
        )
    )
    assert np.array_equal(reference[0].xyz, a.xyz)
    assert np.array_equal(reference[1].xyz, b.xyz)
    with pytest.raises(ValueError, match="orientation"):
        view.pose(dict(row, clock=14))
    with pytest.raises(ValueError, match="pose"):
        view.pose(dict(row, status="unseated"))


def test_missing_motion_columns_are_refused():
    entry = archive.record("A", dict(scores=[0.125, 0.75]))
    assert archive.restore(entry, "A")["scores"][1] == 0.75
    with pytest.raises(ValueError, match="transcript"):
        archive.restore(dict(entry, record="{}"), "A")
    with pytest.raises(ValueError, match="table"):
        archive.rows_to_table("replies", [dict(id=1)])
    a = pa.table({"x": [1.7, 1.0]})
    changed = pa.table({"x": [1.7, 1.0 + 1e-13]})
    assert pkg.equivalent("rotors", a, changed)
    assert not pkg.equivalent("transcripts", a, changed)
    assert not pkg.equivalent("rotors", a, pa.table({"x": [1.7, 2.0]}))


def test_round_trip_from_only_released_files(small, tmp_path, monkeypatch):
    from nanollm.rival import label_report, targets
    from nanollm.workshop import examples

    book, seal = small
    targets.run(tmp_path, list(examples.units()), 1, verify=False, reserve=0)
    controls = label_report.result(tmp_path)
    assert controls["split"]["validation"]["new_launches"] == 0
    for stage in ev.STAGES[1:]:
        ev.assess(tmp_path, stage, ev.admitted(stage, book, seal), 1)
    report = results.result(tmp_path, book, seal)
    for obj, name, data in (
        (ev, "CANDIDATES", book),
        (ev, "SELECTION", seal),
        (results, "REPORT", report),
        (targets, "REPORT", controls),
    ):
        p = tmp_path / f"{obj.__name__}.{name}.json"
        monkeypatch.setattr(obj, name, p)
        atomic_json(p, data)
    assert checkpoint.FORMAT == integrity.RIVAL_POLICIES
    assert integrity.head_files(checkpoint.FORMAT) == pkg.FILES
    output = tmp_path / "export"
    output.mkdir()
    metadata = pkg.prepare(output, tmp_path)
    dest = tmp_path / "recovered"
    args = dict(data_sha=metadata["dataset"]["sha256"], model_sha=metadata["policies"]["sha256"])
    audit = pkg.recover(output, dest, **args)
    assert audit["counts"]["decisions"] == 16
    assert audit["counts"]["targets"] == 16 and audit["counts"]["target_launches"] == 64
    assert label_report.result(dest) == controls
    assert audit["counts"]["launches"] == 320
    assert audit["counts"]["offers"] == 512
    assert audit["counts"]["measurements"] >= 96
    assert ev.catalog(dest / "training") == book
    replay = Snapshot(output / pkg.DATA, sha256=args["data_sha"])
    examples = list(pkg.rows(replay, "decisions", "validation"))
    assert len(examples) == 16 and examples[0]["choice"] == 0
    assert all(z["diagnosis"] == 1 for z in examples)
    assert all(z["selected"] == z["parent"] for z in examples)
    item = next(pkg.rows(replay, "launches", "validation"))
    assert item["status"] == "unseated" and item["dt_ps"] is None
    net = checkpoint.Players.open(output / pkg.MODEL, seed=3421, sha256=args["model_sha"])
    parent = game.openings()[0]
    options = game.offered(3421, 0)[0]
    assert sum(net.offers(parent, options)) == pytest.approx(1)
    frame = league.restore(dest / "training/3421/league/round-000.json.gz")["round"]
    stress = game.Installation(*frame["challenge"]["selected"][0])
    observed = frame["opening"][0]
    assert net.pick(parent, stress, observed).fault == 1
    changed = copy.deepcopy(observed)
    changed[0]["credit"] = 0.8
    with pytest.raises(ValueError):
        net.pick(parent, stress, changed)
    with pytest.raises(FileExistsError):
        pkg.recover(output, dest, **args)
    with pytest.raises(ValueError, match="manifest"):
        checkpoint.Players.open(output / pkg.MODEL, seed=3421, sha256="0" * 64)
