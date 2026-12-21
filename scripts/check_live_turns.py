"""Compare a fresh S8-S8 simulation with the archived training decision and atom coordinates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile import resources
from atompile.fetch import digest
from nanollm.gears import cycle_exam, parts, turn_live
from nanollm.gears import turn_arrays as ta

QUESTION = resources.DRIVE_PREVIEW.parent.parent / "briefs/cycle-placement.json"


def validate_structure(root, key, m, info, mesh):
    folder = root / key
    if m["status"] == "unseated":
        if info is not None or list(folder.iterdir()):
            raise ValueError("Unseated design should not have a loaded pose")
        return
    xyz, graph = folder / "pose.xyz", folder / "pose.npz"
    if digest(xyz) != info["xyz_sha256"] or digest(graph) != info["npz_sha256"]:
        raise ValueError("Changed coordinates or graph")
    pose = mesh.poses(
        0, m["clock"] + m["initial_phase_teeth"], m["span_angstrom"], m["axial_angstrom"]
    )
    a, b = mesh.place(pose)
    with np.load(graph, allow_pickle=False) as data:
        np.testing.assert_allclose(pose, data["pose"], rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            data["positions_angstrom"], np.vstack((a.xyz, b.xyz)), rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(data["atomic_numbers"], np.r_[a.numbers, b.numbers])
        np.testing.assert_array_equal(
            data["bonds"], np.vstack((mesh.driver.bonds, mesh.follower.bonds + len(a)))
        )
        assert len(data["bonds"]) == info["bonds"]
        assert int(data["driver_count"]) == info["driver_count"] == len(a)
    rows = xyz.read_text().splitlines()
    assert int(rows[0]) == len(rows) - 2 == info["atoms"] == len(a) + len(b)
    np.testing.assert_allclose(
        np.loadtxt(xyz, skiprows=2, usecols=(1, 2, 3)),
        np.vstack((a.xyz, b.xyz)),
        rtol=0,
        atol=5.1e-10,
    )
    atoms = np.array([{"H": 1, "C": 6}[r.split()[0]] for r in rows[2:]])
    np.testing.assert_array_equal(atoms, np.r_[a.numbers, b.numbers])


def recover(out):
    from tempfile import TemporaryDirectory

    report = json.loads((out / "result.json").read_bytes())
    assert digest(out / turn_live.demo.NOTICE.name) == turn_live.demo.FILES[turn_live.demo.NOTICE]
    assert report["stress_sha256"] == turn_live.TESTS
    with TemporaryDirectory() as work:
        turn_live.setup(Path(work), report["brief"]["mesh"])
        mesh = parts.Mesh.parse(report["brief"]["mesh"], Path(work) / parts.REFERENCE)
    for name, info in report["geometry"].items():
        primary = report["measurements"][0]["placements"][name]
        validate_structure(out, name, primary["trials"]["nominal"], info, mesh)
    return report


def compare(report, episode):
    """The supplied question and chosen move must match. Check the 5 fs outcomes."""
    q = episode["episode"]
    if q["id"] != report["id"] or q["prompt"] != report["prompt"]:
        raise ValueError("Expected the example training request")
    first = q["proposals"][0]
    lab = report["measurements"][0]
    if lab["dt_ps"] != 0.005 or first["code"] not in lab["placements"]:
        raise ValueError("Include the first training proposal, code 121, at 5 fs")
    history = {r["token"]: r for r in episode["motions"]}
    outcome = lab["placements"][first["code"]]
    for condition in first["trials"]:
        key = condition["condition"]
        a = outcome["trials"][key]
        b = history[condition["token"]]
        if (a["steps"], a["status"], a["admissible"]) != (
            b["steps"],
            b["status"],
            condition["admissible"],
        ):
            raise ValueError("Different trajectory")
        np.testing.assert_allclose(condition["delivery"], a["credit"], atol=1e-8, rtol=0)
        for col in (
            "initial_phase_teeth",
            "peak_reaction_nn",
            "ratio_fraction",
            "load_work_ev",
            "positive_work_ev",
        ):
            np.testing.assert_allclose(a[col], b[col], rtol=1e-7, atol=1e-8)
        print(key, a["status"], a["steps"], a["credit"])


def short_trials(data, inputs):
    """Compare fresh simulations against the independent table of play observations."""
    if data["id"] != cycle_exam.example()["episode"]["id"]:
        raise ValueError("Expected the Cycle Play training example")
    path = inputs / "short/play.parquet"
    table = json.loads(Path("reports/full-short.json").read_bytes())["roles"]["play"]["short"]
    if digest(path) != table["sha256"]:
        raise ValueError("Use the pinned short observations")
    archive = pq.ParquetFile(path).read()
    ids = archive["id"].to_pylist()
    i = ids.index(data["id"])
    signals = ta.unpack("short", archive.slice(i, 1), [ids[i]])
    count = 0
    for player in ("left", "right"):
        spec = data[player]
        if "probes" not in spec:
            continue
        if (
            len(spec["probes"]) != 5
            or list(spec["probes"]) != spec["order"]
            or spec["code"] not in spec["order"]
        ):
            raise ValueError("Unexpected search history")
        for code, row in spec["probes"].items():
            j = ta.CODES.index(code)
            np.testing.assert_array_equal(signals["passed"][0, j], row["passed"])
            for key in ("delivery", "league"):
                np.testing.assert_allclose(signals[key][0, j], row[key], rtol=0, atol=1e-8)
            count += 1
    if count == 0:
        raise ValueError("Need a search player")
    print("Checked", count, "probes from", data["short_trials"] - 1, "distinct short calls")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Folder from turns simulate with the training example")
    p.add_argument(
        "--run", action="store_true", help="First simulate the bundled S8-S8 example here"
    )
    p.add_argument(
        "--short", type=Path, help="Instead check the probes against a Full Turns input cache"
    )
    a = p.parse_args()
    if a.run:
        turn_live.simulate(a.out, path=QUESTION, right="121")
    r = recover(a.out)
    if a.short:
        short_trials(r, a.short)
    else:
        compare(r, cycle_exam.example())
        print("Checked all four motions of", r["id"])
