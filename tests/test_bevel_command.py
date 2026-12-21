"""Standalone launch record and atomic graph, including selected controls."""

import json

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm.bevel import command, dynamics, geometry, study
from nanollm.cli import parser


def args(*options):
    return parser().parse_args(["bevel", "output", *options])


def test_read_design():
    assert command.parse(args("--original"))[0] == dynamics.Design()
    d, t = command.parse(args())
    assert d == dynamics.Design(geometry.Mount(1.375, 1.375, 0.0))
    assert t == dynamics.Run(36.0, 810.0, False, 0.01, 8, 0.0)
    d, t = command.parse(
        args(
            "--drive",
            "1.5",
            "--lateral",
            "0",
            "--load",
            "-360",
            "--start",
            "0.5",
            "--output-tube",
            "0.25",
            "--phase",
            "-.01",
        )
    )
    assert (
        d.mount.drive == 1.5
        and d.mount.output == 1.375
        and d.output_tube == 0.25
        and d.phase == -0.01
    )
    assert t.load == -360 and t.start == 0.5
    cfg = command.settings()
    assert command.parse(args("--index", "41"))[0] == study.candidate(
        cfg, study.designs(cfg)[41], [0.0] * 4
    )
    for q in (
        ["--index", "-1"],
        ["--drive", "nan"],
        ["--original", "--lateral", "0"],
        ["--dt-fs", "100"],
        ["--index", "2592"],
    ):
        with pytest.raises(ValueError):
            command.parse(args(*q))


def test_output_shapes_and_positions(tmp_path):
    dest = tmp_path / "simulation"
    d = dynamics.Design(geometry.Mount(1.5, 1.25, 0.0), 0.002, 1 / 32, -1 / 24)
    trial = dynamics.Run(10.0, 360, True, 0.02, 1, 0.1)
    r = command.measure(dest, d, trial, both=True)
    assert json.loads((dest / "result.json").read_text()) == r
    assert all(digest(dest / k) == v for k, v in r["files"].items())
    assert len(r["paired"]) == 1
    assert [row["trial"]["load"] for row in r["launches"]] == [360, -360]
    assert len((dest / "start.xyz").read_text().splitlines()) == 10094
    with np.load(dest / "assembly.npz", allow_pickle=False) as p:
        assert np.array_equal(p["positions_angstrom"], d.positions(0.1 * geometry.PITCH))
        assert p["bonds"].shape == (14810, 2)
        assert p["centers_angstrom"].shape == (2, 3)
    for row in r["launches"]:
        with np.load(dest / row["trace"], allow_pickle=False) as q:
            assert set(command.COLUMNS) <= set(q.files)
            assert len(q["time_ps"]) == row["steps"] + 1
            assert np.linalg.norm(q["mesh_nn"], axis=1).max() == pytest.approx(
                row["peak_nn"]["mesh"]
            )
            assert q["load_work_ev"][-1] == row["load_ev"]
    with pytest.raises(FileExistsError):
        command.measure(dest, d, trial)


def test_replay_coordinates_and_extrema(tmp_path):
    import base64
    import re

    from scipy.spatial.transform import Rotation

    from nanollm.bevel import view

    dest = tmp_path / "launch"
    d = dynamics.Design(geometry.Mount(1.5, 1.25, 0.1), 0.001, 1 / 32, -1 / 24)
    t = dynamics.Run(16.0, -810, True, 0.009, 1, 0.1)
    r = command.measure(dest, d, t, both=False, refine=True)
    page = (dest / "drive.html").read_text()
    assert len(page) < 1_000_000 and "fetch(" not in page and "<script src=" not in page
    (raw,) = re.findall(r'<script type="application/json" id="data">(.*?)</script>', page)
    obj = json.loads(raw)
    assert {"source": geometry.RAW, "support": view.shafts.PIN}.items() <= obj.items()
    assert len(obj["trials"]) == 2
    assert [p["count"] for p in obj["rotors"]] == [252, 252, 4794, 4794]
    system = geometry.assembly()
    for item, row in zip(obj["trials"], r["launches"], strict=True):
        assert item["goal"] == -810 and item["cold"]
        data = np.frombuffer(base64.b64decode(item["values"]), "<f4").reshape(-1, 8)
        assert 2 <= len(data) == item["count"] <= 1606
        assert data[0, 0] == 0 and data[-1, 0] == pytest.approx(row["elapsed_ps"])
        assert np.min(np.diff(data[:, 0])) > 0
        a, b, c, e, f = item["marks"]
        assert data[a, 3] == pytest.approx(row["peak_nn"]["mesh"])
        assert abs(data[b, 4]) == pytest.approx(row["peak_input_pn_nm"])
        assert data[c, 5] == pytest.approx(row["r_over_sigma"])
        assert data[e, 7] == pytest.approx(
            max(row["peak_nn"]["guide_a"], row["peak_nn"]["guide_b"])
        )
        assert abs(data[f, 2] - data[f, 1]) / geometry.PITCH == pytest.approx(
            row["phase_teeth"], abs=1e-6
        )
        assert data[-1, 6] == pytest.approx(row["load_ev"])
        assert item["load"] / item["supply"] == pytest.approx(row["delivery"])
        for frame in data[[0, -1, c]]:
            angles = [2 * np.pi * d.output_tube, 2 * np.pi * d.input_tube, frame[1], frame[2]]
            positions = d.positions(*map(float, frame[1:3]))
            for chunk, piece in enumerate(obj["rotors"]):
                x = (
                    np.frombuffer(base64.b64decode(piece["coordinates"]), "<i4").reshape(-1, 3)
                    * 0.001
                )
                numbers = np.frombuffer(base64.b64decode(piece["atoms"]), "u1")
                y = Rotation.from_rotvec(np.asarray(piece["axis"]) * angles[chunk]).apply(x)
                y += piece["center"]
                y += item["offsets"][0 if chunk in (1, 2) else 1]
                ids = system.chunks == chunk
                assert np.array_equal(numbers, system.numbers[ids])
                assert np.linalg.norm(y - positions[ids], axis=1).max() < 0.00087
    with pytest.raises(FileExistsError):
        view.render(obj["trials"], dest / "drive.html")
    (dest / "launch-1.npz").write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="Changed trace"):
        view.session(dest, "example")


def test_replay_instant_contact(tmp_path):
    dest = tmp_path / "instant"
    pose = dynamics.Design(phase=0.35)
    record = command.measure(dest, pose, dynamics.Run(4, 360, True, 0.02, 1), both=False)
    launch = record["launches"][0]
    assert launch["steps"] == 0 and launch["status"] == "collision"
    assert (dest / "drive.html").stat().st_size > 1000
