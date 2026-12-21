"""Recover the two bodies from a portable gear pair and stress-test the chosen assembly."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.geometry import Atoms
from nanollm.synthesis.outcomes import work

from . import dynamics, tandem
from .parts import Mesh, Rotor


def open_pair(root):
    report = json.loads((root / "pair.json").read_bytes())
    expected = {"geometry.npz", "pair.xyz", "pair.mol"}
    if report["state"] == "loaded":
        expected.add("motion.npy")
    if (
        report["version"] != "rotor-pair-v1"
        or set(report["files"]) != expected
        or any(digest(root / k) != report["files"][k] for k in expected)
    ):
        raise ValueError("Changed portable assembly")
    mount = tandem.Mount(**report["placement"])
    with np.load(root / "geometry.npz", allow_pickle=False) as file:
        z = file["atomic_numbers"]
        body = file["body_angstrom"]
        coords = file["positions_angstrom"]
        n = int(file["driver_count"])
        edges = file["bonds"]
        src = file["source_index"]
        if (
            not 0 < n < len(z) <= 100000
            or z.ndim != 1
            or not np.isin(z, (1, 6)).all()
            or z.dtype.kind not in "iu"
            or src.shape != z.shape
            or not (coords.shape == body.shape == (len(z), 3))
            or not np.isfinite(body).all()
            or np.abs(body).max() > 200
            or edges.ndim != 2
            or edges.shape[1] != 2
            or edges.dtype.kind not in "iu"
            or edges.min() < 0
            or edges.max() >= len(z)
            or np.any((edges[:, 0] < n) != (edges[:, 1] < n))
        ):
            raise ValueError("Invalid assembly arrays")
        rotors = []
        for name, first, last in (("driver", 0, n), ("follower", n, len(z))):
            r = report[name]
            bonds = edges[(edges[:, 0] >= first) & (edges[:, 0] < last)] - first
            if (
                last - first != r["atoms"]
                or len(bonds) != r["bonds"]
                or r["teeth"] not in (8, 16)
                or np.count_nonzero(src[first:last] == -1) != r["hydrogen_caps"]
            ):
                raise ValueError("Unexpected rotor composition")
            rotor = Rotor(
                r["key"], r["teeth"], Atoms(z[first:last], body[first:last]), bonds, r["source"]
            )
            rotors.append(rotor)
        pair = Mesh(*rotors)
    operation = report["operation"]
    duty = SimpleNamespace(
        load=operation["load_pn_nm"],
        pitch=operation["pitch_ps"],
        support=operation["support_nn"],
        goal=operation["goal"],
    )
    if not 0 < abs(duty.load) <= 2000 or not 15 <= duty.pitch <= 60 or not 3 <= duty.support <= 16:
        raise ValueError("Unsupported operating request")
    phase = report["simulation"].get("initial_phase_teeth", 0.0)
    pose = pair.poses(0, mount.clock + phase, mount.span, mount.axial)
    if not np.allclose(
        pose, report["initial_pose_rad_rad_angstrom_angstrom"], atol=1e-12, rtol=0
    ) or not np.allclose(coords, np.vstack([p.xyz for p in pair.place(pose)]), rtol=0, atol=1e-10):
        raise ValueError("Coordinates do not match the initial pose")
    if report["state"] == "loaded":
        data = np.load(root / "motion.npy", mmap_mode="r", allow_pickle=False)
        if (
            report["trajectory_columns"] != list(dynamics.COLUMNS)
            or data.shape != (report["simulation"]["steps"] + 1, len(dynamics.COLUMNS))
            or not np.allclose(data[0, 1:3], pose[:2], atol=1e-12, rtol=0)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Invalid motion data")
    return report, pair, mount, duty


def conditions(plan, duty):
    """Use fixed beam perturbations. A negative load reverses the nominal request."""
    if plan["version"] != "beam-v1" or plan["dt_ps"] != 0.01 or plan["cases"]["nominal"]:
        raise ValueError("Unexpected control protocol")
    cases = {k: dict(v) for k, v in plan["cases"].items()}
    for case in cases.values():
        if "load_pn_nm" in case:
            case["load_pn_nm"] = round(duty.load * case["load_pn_nm"] / plan["brief"]["load"])
    return cases


def challenge(root, plan, jobs):
    if not 1 <= jobs <= 12:
        raise ValueError("Use up to 12 workers")
    record, pair, mount, duty = open_pair(root)
    cases = conditions(plan, duty)
    n = math.lcm(pair.driver.teeth, pair.follower.teeth)
    folder = root / "panel"
    folder.mkdir(exist_ok=True)
    recipe = dict(
        version="pair-check-v1",
        program=digest(root / "pair.json"),
        inputs=cases,
        cycle=n,
        step=plan["dt_ps"],
        code=digest(Path(__file__)),
        physics={
            name: digest(Path(__file__).with_name(name))
            for name in (
                "dynamics.py",
                "parts.py",
                "kinetic.py",
                "tandem.py",
                "_contact.so",
                "_trajectory.so",
            )
        },
    )
    path = folder / "recipe.json"
    if path.exists() and json.loads(path.read_bytes()) != recipe:
        raise ValueError("Changed simulation protocol")
    if not path.exists():
        atomic_json(path, recipe)
    label = digest(path)

    def test(key):
        case = cases[key]
        path = folder / (key + ".json")
        if not key.replace("_", "").isalpha():
            raise ValueError("Unexpected challenge name")
        if path.is_file():
            data = json.loads(path.read_bytes())
            item = data["result"]
            if data["recipe"] != label or data["name"] != key or data["case"] != case:
                raise ValueError("Mismatched experiment")
        else:
            item = tandem.evaluate(pair, mount, duty, case, pitches=n, dt=plan["dt_ps"])
            atomic_json(path, dict(recipe=label, name=key, case=case, result=item))
        if (
            key == "nominal"
            and record["operation"]["pitches"] == n
            and record["operation"]["max_dt_ps"] == plan["dt_ps"]
            and item != record["simulation"]
        ):
            raise ValueError("Could not reproduce nominal motion on this host")
        return item

    with ThreadPoolExecutor(jobs) as executor:
        evaluations = dict(zip(cases, executor.map(test, cases), strict=True))
    # Treat half-step as a sensitivity repeat, not an independent operating condition.
    physical = [value for key, value in evaluations.items() if key != "half_step"]
    report = dict(
        recipe=label,
        primary=work(physical),
        trials=evaluations,
        refined_pass_equal=evaluations["nominal"]["admissible"]
        == evaluations["half_step"]["admissible"],
        refined_utility_delta=evaluations["half_step"]["utility"]
        - evaluations["nominal"]["utility"],
        mean_utility=float(np.mean([v["utility"] for v in physical])),
        worst_utility=min(v["utility"] for v in physical),
    )
    report_path = folder / "results.json"
    if report_path.exists() and json.loads(report_path.read_bytes()) != report:
        raise ValueError("Altered panel result")
    atomic_json(report_path, report)
    return report
