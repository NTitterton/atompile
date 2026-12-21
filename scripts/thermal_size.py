"""Hold the electron temperature and density acceptance rules fixed on smaller fragments."""

import argparse
import json
from pathlib import Path

import numpy as np
import thermal_density as solver

from atompile.fetch import atomic_json, digest

INNER = tuple(k.replace("-3-", f"-{level}-") for level in (2, 1) for k in solver.LARGE)
SOLVER = Path(solver.__file__)
SETUP = Path(solver.original.__file__)
DEST = Path("runs/thermal-stationary")


def read(file):
    return json.loads(file.read_bytes())


def plan(src, root, key):
    if key not in INNER:
        raise ValueError("Only inner fragments are eligible")
    atom, level, state = key.split("-")
    outer = f"{atom}-3-{state}"
    original = read(root / f"{outer}-300K" / "base.json")["recipe"]["protocol"]
    settings = solver.qm.config(argparse.Namespace(method="pbe", basis="def2-svp", grid=1))
    files = read(src / "inputs/index.json")["files"]
    if (
        original["source"] != files[outer]
        or original["settings"] != settings
        or original["script"] != digest(SOLVER)
        or original["setup"] != digest(SETUP)
        or original["electronic_kelvin"] != 300
        or original["version"] != "thermal-rks-density-v3"
        or original["gradient_tolerance"] != 3e-7
        or original["free_tolerance"] != 1e-10
        or original["max_steps"] != 80
    ):
        raise ValueError("Different calculation on the outer fragment")
    path = src / "inputs" / (key + ".json")
    if digest(path) != files[key]:
        raise ValueError("Changed coordinates")
    sample = read(path)
    topology = sample["topology"]
    numbers = np.array(topology["numbers"], np.int32)
    xyz = np.asarray(sample["coordinates_angstrom"], float)
    h, _, c = topology["center"]
    n = {"1": 30, "2": 57}[level]
    if (
        numbers.shape != (n,)
        or numbers.sum() % 2
        or not np.isin(numbers, [6, 1]).all()
        or xyz.shape != (n, 3)
        or not np.isfinite(xyz).all()
        or (numbers[h], numbers[c]) != (1, 6)
    ):
        raise ValueError("Unexpected inner geometry")
    axis = xyz[h] - xyz[c]
    axis /= np.linalg.norm(axis)
    rec = dict(original, source=files[key], guess=None, driver=digest(Path(__file__)))
    return numbers, xyz, h, axis, rec


def run(src, root, key):
    numbers, xyz, h, axis, rec = plan(src, root, key)
    folder = root / f"{key}-300K"
    folder.mkdir(exist_ok=True, parents=True)
    dm = None
    states = {}
    for tag, delta in (("base", 0.0), ("minus", -solver.STEP), ("plus", solver.STEP)):
        path = folder / (tag + ".json")
        density = folder / (tag + "-density.npy")
        checkpoint = folder / (tag + "-latest.npy")
        details = dict(protocol=rec, offset=delta, site=h)
        if path.exists():
            row = read(path)
            if row["recipe"] != details or row["density"] != digest(density):
                raise ValueError("Changed completed state")
        else:
            if checkpoint.exists():
                raise ValueError(
                    "An earlier calculation stopped here. Preserve its state before retrying."
                )
            shifted = xyz.copy()
            shifted[h] += delta * axis
            print(key, tag, delta, flush=True)
            row, final = solver.calculate(numbers, shifted, rec, tag == "base", dm, checkpoint)
            np.save(density, final, allow_pickle=False)
            if tag == "base":
                row["projected_force_ev_a"] = float(row["forces_ev_a"][h] @ axis)
            row.update(recipe=details, density=digest(density))
            atomic_json(path, row)
        states[tag] = row
        if tag == "base":
            dm = np.load(density, allow_pickle=False)
    summary = dict(
        projected_force_ev_a=states["base"]["projected_force_ev_a"],
        sha256=digest(folder / "base.json"),
        step_angstrom=solver.STEP,
    )
    for kind in ("free_energy_ev", "energy_ev"):
        summary[kind + "_fd"] = (states["minus"][kind] - states["plus"][kind]) / (2 * solver.STEP)
    summary["error_ev_a"] = abs(summary["free_energy_ev_fd"] - summary["projected_force_ev_a"])
    if not summary["error_ev_a"] < 0.005:
        raise ValueError("Inconsistent free energy slope")
    path = folder / "summary.json"
    if path.exists():
        if read(path) != summary:
            raise ValueError("Changed stationary comparison")
    else:
        atomic_json(path, summary)
    print(key, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=Path("runs/electrons"))
    parser.add_argument("--root", type=Path, default=DEST)
    parser.add_argument("--atom", choices=["15558", "15703"])
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    for key in INNER:
        if not args.atom or key.startswith("h" + args.atom + "-"):
            if args.prepare:
                print(key, len(plan(args.src, args.root, key)[0]))
            else:
                run(args.src, args.root, key)
