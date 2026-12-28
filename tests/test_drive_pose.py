"""Export saved launch steps and check the installed coordinates independently."""

import argparse
import json

import numpy as np
import pytest

from atompile import resources
from atompile.fetch import atomic_json, digest
from nanollm import commands
from nanollm.gears import parts
from nanollm.rival import game, session, steady
from nanollm.workshop import drive_pose as pose
from nanollm.workshop import drive_replay as live
from nanollm.workshop import tooth_rows as rows


def parse(source, *options):
    parser = argparse.ArgumentParser()
    commands.configure(parser, "pose")
    return parser.parse_args([str(source), str(source.parent / "pose"), *options])


@pytest.fixture
def recording(tmp_path, monkeypatch):
    settings = session.configure()
    monkeypatch.setattr(game, "settings", lambda: {**settings, "test": dict(pitches=1, dt=0.02)})
    folder = tmp_path / "run"
    live.record(
        folder,
        dict(
            machine=live.MACHINE,
            installation=live.EXAMPLE,
            panel="test",
            workers=1,
            source={"kind": "example"},
        ),
    )
    # Export and validation must work with no contact kernel.
    monkeypatch.setattr(parts, "kernel", lambda: pytest.fail("called a native kernel"))
    return folder


def test_read_a_step_on_either_drive(recording):
    report = json.loads((recording / "result.json").read_bytes())
    for drive in rows.DRIVES:
        for case in steady.CASES:
            q = report["runs"][drive][case]
            with np.load(recording / f"{drive}-{case}.npz", allow_pickle=False) as archive:
                steps, motion = archive["steps"], archive["motion"]
            args = parse(recording, "--case", case, "--drive", drive)
            for event in pose.EVENTS:
                args.at = event
                r, mesh, state, _ = pose.select(recording, args, report)
                step = {"initial": 0, "final": q["result"]["steps"]}.get(
                    event, q["inspection"].get(event)
                )
                assert r["event"] == event and r["step"] == step
                assert r["measurement"] == dict(
                    zip(live.COLUMNS, motion[np.searchsorted(steps, step)].tolist(), strict=True)
                )
                assert r["nearest"]["r_over_sigma"] == pytest.approx(
                    r["measurement"]["min_r_over_sigma"]
                )
                assert r["passed"] == q["result"]["admissible"]
                assert r["failures"] == q["result"]["failed" if drive == "speed" else "failures"]
                assert state[2:] == [report["geometry"][k + "_angstrom"] for k in ("span", "axial")]
                assert (mesh.driver.teeth, mesh.follower.teeth) == (8, 16)
            args.step, args.at = int(steps[8]), None
            r = pose.select(recording, args, report)[0]
            assert r["step"] == int(steps[8]) and r["event"] == "step"
            assert r["measurement"]["time_ps"] == motion[8, 0]
    with pytest.raises(SystemExit):
        parse(recording, "--at", "largest", "--step", "4")


def test_a_viewer_can_read_the_bonds_and_closest_sites(recording, capsys):
    args = parse(recording)
    assert args.cmd == "pose"
    commands.run(args)
    assert "MOL atoms" in capsys.readouterr().out
    dest = args.dest
    report = json.loads((dest / "pose.json").read_bytes())
    assert (report["drive"], report["case"], report["event"]) == (
        "torque",
        "cold_reverse",
        "closest",
    )
    assert all(digest(recording / k) == v for k, v in report["source_sha256"].items())
    assert all(digest(dest / k) == v for k, v in report["files"].items())
    assert (dest / resources.MOORE_NOTICE.name).read_bytes() == resources.MOORE_NOTICE.read_bytes()
    assert live.request(json.loads((dest / "request.json").read_bytes()))[0].vector == list(
        live.MACHINE
    )
    g = report["geometry"]
    n, split = g["sites"], g["driver_sites"]
    with (
        np.load(dest / "geometry.npz", allow_pickle=False) as geometry,
        np.load(recording / "rotors.npz", allow_pickle=False) as original,
    ):
        xyz = geometry["positions_angstrom"]
        body = original["local_angstrom"]
        z = original["atomic_numbers"]
        bonds = original["bonds"]
        assert np.array_equal(body, geometry["body_angstrom"])
        assert np.array_equal(geometry["atomic_numbers"], z)
        assert np.array_equal(geometry["bonds"], bonds)
        assert geometry["driver_count"].item() == split
        caps = geometry["source_index"] == -1
        assert caps.sum() == len(geometry["follower_caps"]) > 0
        assert (z[caps] == 1).all() and not caps[:split].any()
        assert not np.any((bonds[:, 0] < split) != (bonds[:, 1] < split))
        degree = np.bincount(bonds.ravel(), minlength=n)
        for name, start, end in (("S8", 0, split), ("H16", split, n)):
            part = rows.material(name)[0]
            source = geometry["source_index"][start:end]
            retained = source >= 0
            assert np.all(np.diff(source[retained]) > 0)
            before = np.bincount(part.bonds.ravel(), minlength=len(part.atoms))
            assert np.array_equal(degree[start:end][retained], before[source[retained]])
        assert (degree[caps] == 1).all()
        # Preserve the original coordination, including the three-neighbor S8 carbons.
        assert np.count_nonzero((z[:split] == 6) & (degree[:split] == 3)) == 864
    # Complex multiplication checks the independent z rotation convention.
    expected = body.copy()
    for idx, name in ((slice(None, split), "driver"), (slice(split, None), "follower")):
        xy = (body[idx, 0] + 1j * body[idx, 1]) * np.exp(1j * report["measurement"][name + "_rad"])
        expected[idx, 0] = xy.real
        expected[idx, 1] = xy.imag
    expected[split:] += [g["span_angstrom"], 0, g["axial_angstrom"]]
    np.testing.assert_allclose(xyz, expected, atol=1e-12, rtol=0)
    mol = (dest / "pair.mol").read_text().splitlines()
    assert f"M  V30 COUNTS {n} {len(bonds)} 0 0 0" in mol
    atoms = mol[mol.index("M  V30 BEGIN ATOM") + 1 : mol.index("M  V30 END ATOM")]
    assert len(atoms) == n
    lines = (dest / "pair.xyz").read_text().splitlines()
    assert len(lines) == n + 2 and int(lines[0]) == n
    np.testing.assert_allclose(
        np.array([s.split()[1:] for s in lines[2:]], dtype=float), xyz, atol=5.1e-11, rtol=0
    )
    edges = mol[mol.index("M  V30 BEGIN BOND") + 1 : mol.index("M  V30 END BOND")]
    assert np.array_equal(np.array([s.split()[-2:] for s in edges], dtype=int), bonds + 1)
    near = report["nearest"]
    for name in ("driver", "follower"):
        i = near[name + "_index"]
        assert near[name + "_mol_id"] == i + 1
        fields = atoms[i].split()
        assert fields[:4] == ["M", "V30", str(i + 1), "H" if z[i] == 1 else "C"]
        np.testing.assert_allclose(np.array(fields[4:7], dtype=float), xyz[i], atol=5.1e-11, rtol=0)
    assert np.linalg.norm(xyz[near["driver_index"]] - xyz[near["follower_index"]]) == pytest.approx(
        near["distance_angstrom"]
    )
    with pytest.raises(FileExistsError):
        pose.run(args)


def test_invalid_steps_and_unseated_starts(recording):
    path = recording / "result.json"
    result = json.loads(path.read_bytes())
    args = parse(recording)
    with np.load(recording / "torque-cold_reverse.npz", allow_pickle=False) as packet:
        available = packet["steps"]
    missing = int(available[np.flatnonzero(np.diff(available) > 1)[0]]) + 1
    for k in (-1, missing, int(available[-1]) + 1):
        with pytest.raises(ValueError, match="not saved"):
            pose.run(parse(recording, "--step", str(k)))
    q = result["runs"]["torque"]["cold_reverse"]
    q["inspection"]["file"] = "../another-recording.npz"
    atomic_json(path, result)
    with pytest.raises(ValueError, match="filename"):
        pose.run(args)
    q.update(result=dict(status="unseated"), inspection=None)
    atomic_json(path, result)
    with pytest.raises(ValueError, match="seated"):
        pose.run(args)
    assert not args.dest.exists()


@pytest.mark.parametrize("file", ["torque-cold_reverse.npz", "rotors.npz"])
def test_changed_recordings_fail_even_with_recomputed_hashes(recording, file):
    path = recording / file
    args = parse(recording)
    with np.load(path, allow_pickle=False) as data:
        values = dict(data)
    rpath = recording / "result.json"
    report = json.loads(rpath.read_bytes())
    if file == "rotors.npz":
        values["local_angstrom"][120, 0] += 0.01
        item = report["geometry"]
    else:
        values["motion"][0, 5] += 0.1
        item = report["runs"]["torque"]["cold_reverse"]["inspection"]
    np.savez_compressed(path, **values)
    with pytest.raises(ValueError, match="Changed"):
        pose.run(args)
    item["sha256"] = digest(path)
    atomic_json(rpath, report)
    with pytest.raises(ValueError, match="rotors|clearance|extrema"):
        pose.run(parse(recording, "--at", "initial"))
    assert not args.dest.exists()
