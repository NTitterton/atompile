"""Audit fractional orbital occupations and displaced free energies outside the training set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import thermal_density as density
import thermal_electrons as probe

from atompile.fetch import atomic_json, digest


def read(file):
    return json.loads(file.read_bytes())


def check_state(row, protocol, target):
    f = row["energy_ev"] - protocol["kb_ev_k"] * target * row["entropy_kb"]
    occ = np.asarray(row["frontier_occupation"])
    limits = {
        "energy_ha": 1e-8,
        "free_ha": 1e-10,
        "particle": 1e-7,
        "orbital": 1e-4,
        "occupation": 1e-4,
    }
    if protocol["version"] == "thermal-rks-density-v3":
        limits["density"] = 1e-4
    finite = ("energy_ev", "free_energy_ev", "gap_ev", "entropy_kb", "dispersion_ev")
    if (
        not all(math.isfinite(row[k]) for k in finite)
        or not math.isclose(f, row["free_energy_ev"], abs_tol=1e-8, rel_tol=0)
        or row["entropy_kb"] < 0
        or not row["gap_ev"] >= 0
        or occ.shape != (4,)
        or not np.all((occ >= 0) & (occ <= 2))
        or not np.all(np.diff(occ) < 1e-8)
        or set(row["errors"]) != set(limits)
        or any(not 0 <= row["errors"][k] < limit for k, limit in limits.items())
    ):
        raise ValueError("Inconsistent electronic state")


def validate_density(path, sha256, dimension):
    if sha256 != digest(path):
        raise ValueError("Different density")
    mat = np.load(path, allow_pickle=False)
    if (
        mat.shape != (dimension, dimension)
        or mat.dtype.kind != "f"
        or not np.isfinite(mat).all()
        or not np.allclose(mat.T, mat, atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid stored density")


def history_ok(row, rec):
    trace = row["inner_iterations"]
    if not 1 <= len(trace) <= rec["max_steps"]:
        return False
    for step, item in enumerate(trace, 1):
        if item[0] != step or not np.isfinite(item[1:3]).all() or item[2] < 0:
            return False
    last = trace[-1]
    if rec["version"] == "thermal-rks-density-v3" and (
        len(last) != 4 or last[3] is None or not 0 <= last[3] < 5e-7
    ):
        return False
    return last[2] < rec["gradient_tolerance"]


def audit(folder, coords, key, *, stationary=False, matched=False):
    target = 3000 if key == probe.SMALL else 300
    expected = 30 if key == probe.SMALL else 115
    driver = None
    if matched:
        import thermal_size

        if not stationary or key not in thermal_size.INNER:
            raise ValueError("Use the density solver on a smaller fragment")
        expected = 30 if "-1-" in key else 57
        target = 300
        driver = digest(Path(thermal_size.__file__))
    root = folder / f"{key}-{target}K"
    xyz = coords / (key + ".json")
    spec = read(xyz)
    index = read(coords / "index.json")["files"][key]
    h, _, c = spec["topology"]["center"]
    x = np.asarray(spec["coordinates_angstrom"])
    axis = x[h] - x[c]
    axis /= np.linalg.norm(axis)
    data = {name: read(root / (name + ".json")) for name in ("base", "minus", "plus")}
    central = data["base"]
    rec = central["recipe"]["protocol"]
    setting = rec["settings"]
    if (
        rec["source"] != index
        or index != digest(xyz)
        or rec["script"] != digest(Path((density if stationary else probe).__file__))
        or rec.get("driver") != driver
        or rec["version"] != ("thermal-rks-density-v3" if stationary else "thermal-rks-v1")
        or (stationary and rec["setup"] != digest(Path(probe.__file__)))
        or rec["bohr_a"] != probe.qm.BOHR
        or rec["hartree_ev"] != probe.qm.HARTREE
        or rec["gradient_tolerance"] != (3e-7 if stationary else 8e-6)
        or rec["max_steps"] != (80 if stationary else 75)
        or rec["free_tolerance"] != 1e-10
        or x.shape != (expected, 3)
        or not np.isfinite(x).all()
        or spec["topology"]["numbers"][h] != 1
        or spec["topology"]["numbers"][c] != 6
        or rec["electronic_kelvin"] != target
        or rec["kb_ev_k"] != probe.KB
        or setting["method"] != "pbe"
        or setting["basis"] != "def2-svp"
        or setting["functional"] != "pbe,pbe"
        or setting["auxbasis"] != "def2-universal-jfit"
        or setting["atm"]
        or setting["grid"] != 1
        or not setting["grid_response"]
        or setting["spin"]
        or setting["charge"]
    ):
        raise ValueError("Different thermal reference")
    for tag, delta in (("base", 0), ("minus", -probe.STEP), ("plus", probe.STEP)):
        row = data[tag]
        if (
            row["recipe"] != dict(protocol=rec, offset=delta, site=h)
            or row["ao"] != central["ao"]
            or row["ao"] < len(x)
            or not history_ok(row, rec)
        ):
            raise ValueError("Different displacement or invalid convergence")
        validate_density(root / (tag + "-density.npy"), row["density"], row["ao"])
        check_state(row, rec, target)
    force = np.asarray(central["forces_ev_a"])
    net = float(np.linalg.norm(force.sum(0)))
    value = float(force[h] @ axis)
    if (
        force.shape != x.shape
        or not net < 0.005
        or not abs(net - central["net_force_ev_a"]) <= 1e-9
        or not abs(value - central["projected_force_ev_a"]) <= 1e-9
    ):
        raise ValueError("Gradient verification failed")

    def slope(k):
        return (data["minus"][k] - data["plus"][k]) / (2 * probe.STEP)

    free, internal = slope("free_energy_ev"), slope("energy_ev")
    error = abs(value - free)
    stored = read(root / "summary.json")
    if (
        not error < 0.005
        or not abs(free - stored["free_energy_ev_fd"]) < 1e-7
        or not abs(internal - stored["energy_ev_fd"]) < 1e-7
        or not abs(value - stored["projected_force_ev_a"]) < 1e-9
        or stored["step_angstrom"] != probe.STEP
        or not abs(error - stored["error_ev_a"]) < 1e-9
        or stored["sha256"] != digest(root / "base.json")
    ):
        raise ValueError("Unverified free energy derivative")
    return dict(
        atoms=len(x),
        source=index,
        electronic_kelvin=target,
        settings=setting,
        protocol=rec["version"],
        guess=rec.get("guess"),
        projected_force_ev_a=value,
        free_slope_ev_a=free,
        internal_slope_ev_a=internal,
        error_ev_a=error,
        net_force_ev_a=net,
        orbitals=central["ao"],
        entropy_kb=central["entropy_kb"],
        frontier_occupation=central["frontier_occupation"],
        gap_ev=central["gap_ev"],
        states={
            name: dict(
                sha256=digest(root / (name + ".json")),
                steps=len(row["inner_iterations"]),
                density=row["density"],
                energy_ev=row["energy_ev"],
                free_energy_ev=row["free_energy_ev"],
                checks=row["errors"],
            )
            for name, row in data.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    p.add_argument("--density", action="store_true", help="Check the stricter density protocol")
    p.add_argument("--inputs", type=Path, default=Path("runs/electrons/inputs"))
    p.add_argument("--report", type=Path, default=Path("reports/thermal-contacts.json"))
    p.add_argument("--keys", nargs="*", choices=probe.LARGE, default=probe.LARGE)
    a = p.parse_args()
    if len(set(a.keys)) != len(a.keys):
        p.error("Select distinct sites")
    folder = a.folder or Path("runs/thermal-stationary" if a.density else "runs/thermal-electrons")
    points = {k: audit(folder, a.inputs, k, stationary=a.density) for k in (probe.SMALL, *a.keys)}
    result = dict(
        version="thermal-audit-v1",
        step_angstrom=probe.STEP,
        solver=digest(Path((density if a.density else probe).__file__)),
        complete=set(a.keys) == set(probe.LARGE),
        cases=points,
    )
    atomic_json(a.report, result)
    for name, row in points.items():
        print(name, row["projected_force_ev_a"], row["free_slope_ev_a"], row["error_ev_a"])
