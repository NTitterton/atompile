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
