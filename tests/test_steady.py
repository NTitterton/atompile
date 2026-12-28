"""Independent tests of the torque command, its action reader and the measured closest pair."""

import json

import numpy as np
import pytest

from atompile import resources
from atompile.fetch import digest
from nanollm import cli
from nanollm.geometry import Atoms
from nanollm.rival import bench, command, program, steady


def response():
    root = resources.DRIVE_PREVIEW.parents[2]
    b, s = bench.request(command.read(root / "examples/briefs/repair.json"))
    edit = program.Edit.parse("006000059005007000")
    return dict(
        opening=b.program,
        installation=s.vector,
        manual_edit=str(edit),
        proposed=edit.apply(b).program,
    )


def greedy():
    x = response()
    move = program.Edit.parse(x.pop("manual_edit"))
    p = np.eye(61)[list(move.values)]
    return dict(x, prediction=dict(code=str(move), probabilities=p.tolist()))


def test_recorded_input_only():
    b, s, e, kind = steady.read_action(dict(greedy(), test={"opening": None}))
    assert b.program == response()["opening"] and s.vector == response()["installation"]
    assert str(e) == "006000059005007000" and kind == "recorded_greedy"
    assert steady.read_action(response()) == (b, s, e, "recorded_manual")


@pytest.mark.parametrize(
    "fault",
    [
        "direction",
        "build",
        "token",
        "shape",
        "invalid",
        "signed",
        "fraction",
        "inf",
        "both",
        "absent",
    ],
)
def test_ambiguous_or_invalid_response(fault):
    x = greedy()
    p = x["prediction"]["probabilities"]
    if fault == "direction":
        x["installation"][1] = 1.01
    if fault == "build":
        x["proposed"][2] = 81.99
    if fault == "token":
        x["prediction"]["code"] = "002000059005007000"
    if fault == "shape":
        p.pop()
    if fault == "invalid":
        p[0][6], p[0][9] = 0.7, 0.3
    if fault == "signed":
        p[0][6], p[0][0] = 1.1, -0.1
    if fault == "fraction":
        p[0][6] = 0.85
    if fault == "inf":
        p[1][0] = np.inf
    if fault == "both":
        x["manual_edit"] = x["prediction"]["code"]
    if fault == "absent":
        x.pop("prediction")
    with pytest.raises(ValueError):
        steady.read_action(x)


def test_shortest_distance_need_not_be_tightest_contact():
    left = Atoms(np.array([6]), np.zeros((1, 3)))
    right = Atoms(np.array([1, 6]), np.array([[2.2, 0.0, 0.0], [0.0, 2.3, 0.0]]))
    a = steady.nearest(left, right, 0.99)
    assert a["driver_index"] == 0 and a["follower_index"] == 2
    assert a["delta_angstrom"] == [0.0, 2.3, 0.0]
    assert a["r_over_sigma"] == pytest.approx(2.3 / (3.4 * 0.99))


def test_absent_motion():
    assert steady.motion(None, dict(status="unseated"), None) == (None, None)
    with pytest.raises(ValueError):
        steady.motion(None, dict(status="completed"), None)


def test_reject_existing_folder_and_ambiguous_options(tmp_path):
    p = tmp_path / "example.json"
    p.write_text(json.dumps(response()))
    parser = cli.parser()
    with pytest.raises(FileExistsError):
        steady.run(parser.parse_args(["steady", str(tmp_path)]))
    dest = tmp_path / "data"
    args = parser.parse_args(
        ["steady", str(dest), "--example", str(p), "--edit", "006000059005007000"]
    )
    with pytest.raises(ValueError):
        steady.run(args)
    assert not dest.exists()


def check_case(path, v, r):
    assert digest(path / "rotors.npz") == v["geometry_sha256"]
    with np.load(path / "rotors.npz", allow_pickle=False) as raw:
        first = raw["driver_count"].item()
        pos = raw["local_angstrom"]
        edges = raw["bonds"]
        z = raw["atomic_numbers"]
    assert pos.shape == (v["sites"], 3) and edges.shape == (v["bonds"], 2)
    assert np.all((edges[:, 0] < first) == (edges[:, 1] < first))
    for k, row in v["cases"].items():
        m = row["result"]
        if m["status"] == "unseated":
            assert row["inspection"] is None and not (path / (k + ".npz")).exists()
            continue
        details = row["inspection"]
        pair = details["pair"]
        store = path / (k + ".npz")
        assert digest(store) == details["sha256"]
        with np.load(store, allow_pickle=False) as a:
            steps = a["steps"]
            data = a["motion"]
        assert len(steps) == details["samples"] and steps[0] == 0 and steps[-1] == m["steps"]
        assert m["steps"] // 2 in steps and np.all(np.diff(steps) > 0)
        assert details["peak_load_step"] in steps
        assert len(r["columns"]) == data.shape[1]
        i, j = pair["driver_index"], pair["follower_index"]
        assert 0 <= i < first <= j < len(pos)
        assert (pair["driver_z"], pair["follower_z"]) == (z[i], z[j])
        rownum = np.where(steps == details["closest_step"])[0].item()
        frame = dict(zip(r["columns"], data[rownum], strict=True))

        def turn(idx, angle):
            x, y, h = pos[idx]
            return np.array(
                [x * np.cos(angle) - y * np.sin(angle), y * np.cos(angle) + x * np.sin(angle), h]
            )

        diff = (
            turn(j, frame["follower_rad"])
            - turn(i, frame["driver_rad"])
            + [m["span_angstrom"], 0.0, m["axial_angstrom"]]
        )
        sigma = ({12: 3.4, 7: 3.025, 2: 2.65}[z[i] + z[j]]) * m["request"]["scale"]
        np.testing.assert_allclose(diff, pair["delta_angstrom"], rtol=0, atol=1e-12)
        assert np.linalg.norm(diff) / sigma == pytest.approx(frame["min_r_over_sigma"])
        assert frame["min_r_over_sigma"] == m["min_r_over_sigma"]


def test_single_cold_and_moving_experiment(tmp_path):
    dest = tmp_path / "a"
    steady.run(cli.parser().parse_args(["steady", str(dest), "--edit", "006000059005007000"]))
    r = command.read(dest / "result.json")
    assert not r["unchanged"] and r["edit"] == "006000059005007000"
    assert r["opening"]["passes"] == 0
    # An independent binary may take different contact paths.
    assert r["proposed"]["passes"] > r["opening"]["passes"]
    for k in ("opening", "proposed"):
        x = r[k]
        assert x["machine"] == command.read(dest / (k + ".json"))["machine"]
        check_case(dest / k, x, r)
        credit = [t["result"]["credit"] for t in x["cases"].values()]
        assert x["score"] == pytest.approx((min(credit) + sum(credit) / 4) / 2)
    assert (dest / resources.MOORE_NOTICE.name).is_file()
