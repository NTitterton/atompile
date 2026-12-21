"""A portable, deliberately tiny set of gear-shaped records with real atom indices."""

import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, pair, rotors
from atompile.fetch import atomic_json, digest
from nanollm.gears import parts
from nanollm.geometry import Atoms


def test_default_and_valid_partitions_cover_all_pair_tables():
    for name in rotors.TABLES:
        if name in ("assembly_edits", "reducer_motion", "reducer_prompts"):
            assert rotors.splits_for(name) == ("test",)
        elif name in ("large_cycles", "long_drive", "large_motor"):
            assert rotors.splits_for(name) == ("diagnostic",)
        else:
            assert rotors.splits_for(name) == ("train", "play", "validation", "test")
    with pytest.raises(ValueError, match="Unknown"):
        rotors.splits_for("unregistered")


def part(name):
    xyz = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    return dict(
        split="reference",
        part=name,
        teeth=int(name[1:]),
        edit=1,
        source_id="fixture",
        operations=["tip-"],
        atomic_numbers=[6, 1, 1, 1, 1],
        positions_angstrom=xyz,
        edges=[[0, i] for i in range(1, 5)],
        source_index=[0, 1, 2, 3, -1],
        deleted=[4, 5],
        cap_bond_source=[[0, 4]],
        mass_da=12.011 + 4 * 1.008,
        inertia_amu_a2=4 * 1.008,
    )


TOKENS = ["001", "101", "205", "302", "402"]
PROMPT = dict(
    split="train",
    request_id="input",
    pair="S8-S16",
    center_distance_angstrom=5.0,
    center_axial_angstrom=1.0,
    target=TOKENS,
    legal_codes=[[v] for v in TOKENS],
)
ROW = dict(
    split="test",
    request_id="test",
    pair="S8-S16",
    codes=TOKENS,
    driver_edit=1,
    follower_edit=1,
    registration=2,
    driver_start=3,
    follower_start=15,
    span_angstrom=5.50,
    axial_angstrom=-0.25,
    spacing_error_angstrom=0.25,
    axial_error_angstrom=-0.25,
    sigma_multiplier=0.99,
    status="completed",
    steps=1600,
    initial_phase_teeth=0.023,
    load_pn_nm=150.0,
    pitch_ps=32.0,
    dt_ps=0.02,
    requested_pitches=1,
    cold_start=False,
    support_nn=8.0,
    goal="delivery",
    admissible=True,
)


@pytest.fixture()
def snapshot(tmp_path):
    root = tmp_path / "pile"
    files = {}
    for name, split, records in [
        ("assembly_parts", "reference", [part("S8"), part("S16")]),
        (
            "assembly_motion",
            "test",
            [
                ROW,
                dict(ROW, status="unseated", steps=0, initial_phase_teeth=None, admissible=False),
            ],
        ),
        ("assembly_prompts", "train", [PROMPT]),
    ]:
        key = f"data/{name}/{split}/{name}-{split}.parquet"
        path = root / key
        path.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(records), path, row_group_size=1)
        files[key] = dict(
            config=name,
            split=split,
            rows=len(records),
            sha256=digest(path),
            bytes=path.stat().st_size,
        )
    atomic_json(root / "manifest.json", dict(files=files))
    return root


def test_graph_is_available_before_teacher_or_seating(snapshot):
    rig = rotors.Rig(snapshot, sha256=digest(snapshot / "manifest.json"))
    safe = {k: v for k, v in PROMPT.items() if k not in ("target", "request_id")}
    proposal = rig.program(safe, TOKENS)
    assert proposal.state == "proposal"
    np.testing.assert_allclose(proposal.pose, [0, math.pi + math.tau / 16 * 2.5, 5.25, 0])
    with pytest.raises(ValueError, match="Illegal"):
        rig.program(PROMPT, [*TOKENS[:4], "499"])
    assert rig.part("S8", 1) is proposal.variants[0]
    assert not rig.part("S8", 1).part.atoms.xyz.flags.writeable
    g = proposal.graph()
    assert g["atomic_numbers"].tolist() == [6, 1, 1, 1, 1] * 2
    assert g["positions_angstrom"].shape == (10, 3)
    assert g["bonds"].tolist()[-1] == [5, 9]
    assert g["contact_index"].tolist() == [[i, j] for i in range(5) for j in range(5, 10)]


def test_perturbed_mount_rotates_each_side_once(snapshot):
    rig = rotors.Rig(snapshot)
    row = rig.row("assembly_motion", "test", 0)
    p = rig.measured(row)
    assert p.state == "seated" and p.mount.clock == 15
    np.testing.assert_allclose(p.pose, [0, math.pi + math.tau / 16 * 15.523, 5.5, -0.25])
    v = p.graph()["positions_angstrom"]
    np.testing.assert_allclose(v[1], [-(2**-0.5), 2**-0.5, 0])
    np.testing.assert_allclose(v[6], [math.cos(p.pose[1]) + 5.5, math.sin(p.pose[1]), -0.25])
    failed = rig.measured(rig.row("assembly_motion", "test", 1))
    assert failed.state == "unseated_registration"
    assert failed.pose[1] == math.pi + math.tau / 16 * 15.5
    for change in [
        dict(registration=0),
        dict(follower_start=16),
        dict(driver_start=8),
        dict(initial_phase_teeth=None),
        dict(initial_phase_teeth=0.5),
        dict(sigma_multiplier=0),
        dict(codes=["101", *TOKENS[1:]]),
        dict(codes=["023", *TOKENS[1:]]),
    ]:
        with pytest.raises(ValueError):
            rig.measured(dict(row, **change))


@pytest.mark.parametrize(
    "change",
    [
        dict(cap_bond_source=[[0, 2]]),
        dict(cap_bond_source=[[1, 5]]),
        dict(source_index=[0, 1, 3, 2, 4]),
        dict(deleted=[4, 4]),
        dict(teeth=16),
        dict(inertia_amu_a2=1.0),
        dict(edges=[[0, 2], [0, 1], [0, 3], [0, 5]]),
        dict(atomic_numbers=[6, 6, 6, 6, 6]),
    ],
)
def test_bad_cap_or_atom_map_rejected(change):
    with pytest.raises(ValueError):
        rotors.variant(dict(part("S8"), **change))


@pytest.mark.parametrize("z,r", [(1, 2.90), (6, 3.20), (1, 7.77), (6, 8.5)])
def test_cross_edges_include_switch_derivative(z, r):
    a = Atoms(np.array([6]), np.zeros((1, 3)))

    def evaluate(distance):
        b = Atoms(np.array([z]), np.array([[distance, 0, 0.0]]))
        return rotors.contacts(a, b, 1.01)

    g = evaluate(r)
    h = 1e-5
    derivative = (evaluate(r - h)["energy_ev"][0] - evaluate(r + h)["energy_ev"][0]) / (2 * h)
    np.testing.assert_allclose(
        g["force_on_follower_ev_a"], [[derivative, 0, 0]], rtol=1e-7, atol=1e-12
    )
    assert evaluate(12.0)["contact_index"].shape == (0, 2)
    assert evaluate(12.0)["force_on_follower_ev_a"].shape == (0, 3)
    assert np.isfinite(evaluate(0.0)["energy_ev"]).all()


@pytest.mark.skipif(not parts.LIBRARY.exists(), reason="Build optional contacts")
def test_contact_totals_against_native(snapshot):
    p = rotors.Rig(snapshot).measured(ROW)
    g = p.graph()
    native = p.mesh.contacts(p.pose, scale=p.scale)
    f = g["force_on_follower_ev_a"]
    np.testing.assert_allclose(np.r_[g["energy_ev"].sum(), f.sum(axis=0)], native[:4], atol=1e-12)
    assert g["distance_angstrom"].min() == pytest.approx(native[6])


def test_manifest_and_materialization(snapshot, tmp_path, capsys):
    with pytest.raises(ValueError, match="manifest"):
        rotors.Rig(snapshot, sha256="0" * 64)
    for bad in [-1, 2, True]:
        with pytest.raises(ValueError, match="Row"):
            rotors.Rig(snapshot).row("assembly_motion", "test", bad)
    with pytest.raises(ValueError, match="edition"):
        rotors.Rig(snapshot).row("assembly_edits", "test", 0)
    dest = tmp_path / "example"
    cli.run(
        cli.parser().parse_args(["pair", str(snapshot), str(dest), "--split", "test", "--row", "1"])
    )
    assert json.loads(capsys.readouterr().out)["state"] == "unseated_registration"
    report = json.loads((dest / "record.json").read_bytes())
    assert report["replay"] is None
    assert set(report["files"]) == {"pair.xyz", "pair.mol", "geometry.npz", "contacts.npz"}
    assert all(digest(dest / k) == v for k, v in report["files"].items())
    with np.load(dest / "geometry.npz", allow_pickle=False) as f:
        assert f["source_index"].tolist() == [0, 1, 2, 3, -1] * 2
        assert f["follower_caps"].tolist() == [[0, 4]]
    with pytest.raises(ValueError, match="directory"):
        pair.export(snapshot, dest, split="test")
    with pytest.raises(ValueError, match="directory"):
        pair.export(snapshot, snapshot / "inner", split="test")
    with pytest.raises(ValueError, match="prompt"):
        pair.export(snapshot, tmp_path / "bad", split="test", codes=TOKENS)
    rowpath = next((snapshot / "data" / "assembly_motion").rglob("*.parquet"))
    rowpath.write_bytes(rowpath.read_bytes() + b"X")
    with pytest.raises(ValueError, match="Unverified"):
        pair.export(snapshot, tmp_path / "bad", split="test")
    assert not (tmp_path / "bad").exists()
    report = pair.export(snapshot, tmp_path / "fresh", table="assembly_prompts")
    assert report["state"] == "proposal"


def test_replay_recomputes_seating_and_reports_disagreement(snapshot, monkeypatch):
    rig = rotors.Rig(snapshot)
    p = rig.measured(ROW)

    def reject(mesh, mount, **kwargs):
        assert "phase" not in kwargs and mount.clock == 15 and kwargs["scale"] == 0.99
        raise ValueError("No initial collision-free mesh")

    monkeypatch.setattr(pair.tandem, "run", reject)
    result, trace = pair.replay(p, ROW)
    assert trace is None
    assert result["differences"]["status"] == dict(snapshot="completed", replay="unseated")
    assert result["differences"]["admissible"]["replay"] is False


def test_motor_replay_uses_effective_mount(snapshot, monkeypatch):
    rig = rotors.Rig(snapshot)
    row = dict(
        ROW,
        pitches=1,
        requested_steps=1600,
        condition="rest",
        stiffness_n_m=100.0,
        damping_ratio=0.3,
        applied_torque_pn_nm=75.0,
    )

    def run(mesh, mount, req, *, stiffness, zeta, cold, pitches, record):
        assert mesh.driver.teeth == 8 and mount.span == 5.5 and mount.clock == 15
        assert req.start == req.span_delta == req.axial_delta == 0
        assert req.scale == 0.99 and req.dt_ps == 0.02 and req.loads == (150.0,)
        assert stiffness == 100 and zeta == 0.3 and record and cold and pitches == 1
        return dict(steps=1600, torque_pn_nm=75.0, initial_phase_teeth=0.023), np.zeros((1601, 17))

    monkeypatch.setattr(pair.coupled, "run", run)
    report, trace = pair.replay(rig.measured(row), row)
    assert report["mode"] == "torque" and len(trace) == 1601
    assert "applied_torque_pn_nm" in report["compared"]
    assert not report["differences"]
    with pytest.raises(ValueError):
        pair.powered(rig.measured(row), dict(row, requested_steps=1599))


@pytest.mark.parametrize("powered", [False, True])
def test_archived_guide_position_and_angles_without_cad(tmp_path, powered):
    from atompile.release import Package

    source = tmp_path / "subset"
    package = Package(source)
    variants = []
    for key in ("S16", "S32"):
        row = part(key)
        variants.append(
            dict(
                rotor=key,
                edit=1,
                source=row["source_id"],
                recipe=row["operations"],
                atomic_numbers=row["atomic_numbers"],
                positions_angstrom=row["positions_angstrom"],
                bond_index=row["edges"],
                retained=[0, 1, 2, 3],
                cap_edges=row["cap_bond_source"],
                removed=row["deleted"],
                inertia_amu_a2=row["inertia_amu_a2"],
            )
        )
    clock = 25
    alpha = math.tau / 16
    beta = math.pi + math.tau / 32 * (clock + 0.5)
    data = dict(step=10, time_ps=0.2, phase_teeth=0.0)
    if powered:
        data.update(driver_rad=alpha, follower_rad=beta - math.tau / 32, travel_angstrom=0.25)
    else:
        data.update(drive_rad=alpha, output_rad=beta - math.tau / 32)
    motion = dict(
        design="example",
        start=19,
        driver_edit=1,
        follower_edit=1,
        span_angstrom=5.0,
        axial_angstrom=0.0,
        dt_ps=0.02,
        clock=clock,
        sigma_multiplier=0.995,
        samples=[data],
        status="completed",
        initial_phase_teeth=0.0,
    )
    name = "large_motor" if powered else "long_drive"
    for key, split, records in [
        ("large_parts", "reference", variants),
        (name, "diagnostic", [motion]),
    ]:
        path = tmp_path / f"{key}.parquet"
        pq.write_table(pa.Table.from_pylist(records), path)
        package.table(key, split, path)
    atomic_json(source / "manifest.json", dict(files=package.files))
    rig = rotors.LargeRig(source)
    stored = rig.row(name, "diagnostic", 0)
    initial = rig.measured(stored)
    assert initial.mesh.follower.teeth == 32 and initial.mount.clock == 25
    np.testing.assert_allclose(initial.pose, [0.0, beta, 5.0, 0.0])
    loaded = rig.measured(stored, step=10)
    np.testing.assert_allclose(
        loaded.pose, [alpha, beta - math.tau / 32, 5.25 if powered else 5.0, 0.0]
    )
    np.testing.assert_allclose(loaded.graph()["positions_angstrom"][1], [0, 1, 0], atol=1e-12)
    with pytest.raises(ValueError, match="sample"):
        rig.measured(stored, step=1)
    with pytest.raises(ValueError, match="angles"):
        rig.measured(dict(stored, samples=[dict(data, time_ps=0.5)]), step=10)
    with pytest.raises(ValueError, match="split"):
        rig.row(name, "test", 0)
    out = tmp_path / "row"
    assert pair.export(source, out, table=name, step=10)["state"] == "sample"
    with np.load(out / "geometry.npz", allow_pickle=False) as g:
        np.testing.assert_array_equal(g["positions_angstrom"], loaded.graph()["positions_angstrom"])
