"""From tabular rotor records to atom ids, cap endpoints and launch velocities."""

import math

import numpy as np
import pyarrow as pa
import pytest

from atompile import rebuild_geometry as g
from nanollm.rival.game import Installation
from nanollm.workshop import rebuild as r
from nanollm.workshop import rebuild_archive as a
from nanollm.workshop import rebuild_inputs as data


class Tables:
    def __init__(self):
        self.tables = {}

    def batches(self, table, split):
        return self.tables[table, split].to_batches(max_chunksize=8)


@pytest.fixture(scope="module")
def complete():
    site = Installation(7, 0.0, 0.0, 0.5, -0.2, 0.1)
    labels = [dict(passed=[1] * 8, work=0.25)] * 7
    db = Tables()
    db.tables["rotors", "geometry"] = a.rotors()
    rows = []
    m = a.Measurements()
    for stage in r.PANELS[1:]:
        if stage != "opening":
            rows.append(data.game_row(stage, 0, site, labels[0], labels))
        spec = r.mode(stage)
        results = []
        for design in dict.fromkeys(r.assigned(stage, site)):
            pair = {}
            mesh, _ = design.assembly()
            conv = a.rows.dynamics.INERTIA_CONVERSION
            for drive in a.rows.DRIVES:
                pair[drive] = []
                for c in site.trials():
                    if drive == "speed":
                        n, dt = a.rows.speed_grid(c, spec)
                    else:
                        duration = c["pitch_ps"] * spec["pitches"]
                        n = 2 * math.ceil(0.5 * duration / spec["dt"])
                        dt = duration / n
                    pair[drive].append(
                        dict(
                            status="completed",
                            initial_phase_teeth=-0.125,
                            driver_inertia_ev_ps2=mesh.driver.inertia * conv
                            if drive == "torque"
                            else None,
                            follower_inertia_ev_ps2=mesh.follower.inertia * conv
                            if drive == "torque"
                            else None,
                            dt_ps=dt,
                            steps=n,
                            requested_steps=n,
                            credit=0.5,
                            admissible=True,
                            failed=[],
                            failures=[],
                        )
                    )
            results.append(pair)
        m.emit(stage, 0, site, results, None)
    db.tables["measurements", "test"] = m.table(rows)
    db.tables["games", "test"] = pa.Table.from_pylist(rows, schema=a.GAMES)
    return db


@pytest.fixture(scope="module")
def drawings(complete):
    return g.Drawings.from_tables(complete)


def test_cut_reconstruction(complete, drawings):
    assert set(drawings.parts_by_mask) == set(a.GRAPH)
    assert [len(v.caps) for v in drawings.parts_by_mask.values()] == [0, 40, 104, 0, 320]
    assert [len(v.removed) for v in drawings.parts_by_mask.values()] == [0, 96, 264, 0, 928]
    graph = complete.tables["rotors", "geometry"].to_pylist()
    with pytest.raises(ValueError, match="Missing"):
        g.recover(graph[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        g.recover(graph + graph[:1])
    graph[1]["caps"][0][0] += 3
    with pytest.raises(ValueError, match="Stored"):
        g.recover(graph)
    graph[0]["bond_index"][0][1] = -1
    with pytest.raises(ValueError, match="Invalid"):
        g.recover(graph)


@pytest.mark.parametrize("stage", ["screen", "test", "refine", "endurance"])
@pytest.mark.parametrize(
    "code,n,caps", [("start", 15792, 320), ("D", 15736, 360), ("F", 15632, 424)]
)
def test_starting_conditions(complete, drawings, stage, code, n, caps):
    row, trial = g.read(complete, stage, 0, code, "speed", "warm_reverse")
    state = drawings.launch(row, trial)
    z = state["atomic_numbers"]
    pos = state["positions_angstrom"]
    assert len(z) == n and pos.shape == (n, 3)
    driver = state["component"] == "S8"
    assert driver.sum() == n - 11274
    a1, a2 = state["bond_index"].T
    assert np.array_equal(driver[a1], driver[a2])
    cap = state["source_site"] == -1
    assert cap.sum() == caps
    assert np.all(z[cap] == 1)
    assert np.array_equal(cap, state["cap_from"] >= 0)
    assert np.array_equal(cap, state["cap_toward"] >= 0)
    edges = cap[a1] | cap[a2]
    assert edges.sum() == caps
    assert np.allclose(
        np.linalg.norm(pos[a1[edges]] - pos[a2[edges]], axis=1), 1.095, rtol=0, atol=1e-9
    )
    s = trial["span_angstrom"]
    w = -math.pi / 4 / trial["pitch_ps"]
    velocities = state["velocities_angstrom_ps"]
    assert np.allclose(velocities[:, 2], 0)
    for part, offset, expected in ((driver, 0.0, w), (~driver, s, -w / 2)):
        x, y = pos[part, 0] - offset, pos[part, 1]
        u, v = velocities[part, :2].T
        assert np.allclose(x * u + y * v, 0.0)
        assert np.allclose(x * v - y * u, expected * (x * x + y * y))
    b = g.match(row, trial)
    right = drawings.parts_by_mask["H16", 963].part
    left = drawings.parts_by_mask["S8", b["s8_mask"]].part
    assert np.allclose(left.placed(7 * math.pi / 4).xyz, pos[driver])
    beta = math.pi + (math.pi / 8) * ((b["clock"] - 7) % 16 + 0.375)
    assert np.allclose(right.placed(beta, [s, 0, trial["axial_angstrom"]]).xyz, pos[~driver])
    _, cold = g.read(complete, stage, 0, code, "torque", "cold_forward")
    assert not np.any(drawings.launch(row, cold)["velocities_angstrom_ps"])


def test_two_actions_same_site(complete, drawings):
    row, trial = g.read(complete, "screen", 0, "A", "torque", "warm_forward")
    assert (row, trial) == g.read(complete, "screen", 0, "B", "torque", "warm_forward")
    assert trial["panel"] == "screen" and trial["candidate"] == 1
    assert len(complete.tables["measurements", "test"]) == 4 * 6 * 8
    for k, v in dict(
        driver_start=0,
        admissible=False,
        panel="opening",
        source_id="train.0000",
        initial_phase_teeth=None,
        clock=20,
        status="unseated",
        pitch_ps=0,
        case="warm_reverse",
        candidate=0,
        scale=-1,
    ).items():
        with pytest.raises(ValueError):
            drawings.launch(row, dict(trial, **{k: v}))
    with pytest.raises(ValueError, match="Missing physical start"):
        g.read(complete, "test", 1, "A", "torque", "warm_forward")
    with pytest.raises(ValueError, match="Ambiguous"):
        g.unique(complete, "measurements", "test", id="screen.0000", candidate=0)
    with pytest.raises(ValueError, match="assembly"):
        g.read(complete, "train", 0, "G", "torque", "cold_forward")


def test_torque_reconstruction(complete, drawings):
    m = complete.tables["measurements", "test"].to_pylist()
    rows = complete.tables["games", "test"].to_pylist()
    assert g.verify_starts(drawings, rows, reversed(m)) == dict(
        games=4, measurements=192, unseated=0, torque=96, phase_disagreements=0
    )
    with pytest.raises(ValueError, match="Repeated"):
        g.verify_starts(drawings, rows, m + m[:1])
    with pytest.raises(ValueError, match="Missing"):
        g.verify_starts(drawings, rows, m[:-1])
    m[0]["initial_phase_teeth"] = -0.065
    assert g.verify_starts(drawings, rows, m)["phase_disagreements"] == 1
    m[0]["status"] = "unseated"
    with pytest.raises(ValueError, match="Unseated"):
        g.verify_starts(drawings, rows, m)
    m[0].update(admissible=False, initial_phase_teeth=None)
    rows[0]["passed"][0][0] = 0
    rows[0]["feedback"][0] = 0
    rows[0]["prompt"] = g.game.prompt(rows[0]["installation"], rows[0]["feedback"])
    rows[0]["score"] = g.game.scores(rows[0]["passed"]).tolist()
    assert g.verify_starts(drawings, rows, m)["unseated"] == 1
    m[4]["driver_inertia_ev_ps2"] += 1.0
    with pytest.raises(ValueError, match="moment"):
        g.verify_starts(drawings, rows, m)


def test_ase_units(complete, drawings):
    units = pytest.importorskip("ase.units")
    row, trial = g.read(complete, "test", 0, "F", "torque", "warm_forward")
    atoms, bonds = drawings.ase(row, trial)
    state = drawings.launch(row, trial)
    assert len(atoms) == 15632 and not atoms.pbc.any()
    assert np.allclose(atoms.get_positions(), state["positions_angstrom"])
    assert np.allclose(atoms.get_velocities() * 1000 * units.fs, state["velocities_angstrom_ps"])
    assert np.allclose(atoms.get_masses(), np.where(atoms.numbers == 1, 1.008, 12.011))
    assert np.array_equal(atoms.arrays["source_site"], state["source_site"])
    assert np.array_equal(bonds, state["bond_index"])
    assert atoms.info["id"] == "test.0000"
