"""Compare a potential-mixed electronic solution with the stored density at the same geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import thermal_density as density
import thermal_guess as potential
from thermal_audit import check_state, history_ok, validate_density

from atompile.fetch import atomic_json, digest


def read(path):
    return json.loads(path.read_bytes())


def converged(steps):
    """Recheck the stopping rule and require a continuous, finite trace."""
    if not 1 <= len(steps) <= 80:
        return False
    for i, row in enumerate(steps, 1):
        p, d = row["potential"], row["density"]
        if row["step"] != i or min(p, d) < 0 or not np.isfinite([p, d]).all():
            return False
        if (max(p, d) < 2e-10) != (i == len(steps)):
            return False
    return True


def differences(overlap, first, second, electrons):
    """Compare two spin-summed density operators in an orthonormal basis."""
    triangle = np.linalg.cholesky(overlap)
    a, b = (triangle.T @ dm @ triangle for dm in (first, second))
    if max(abs(m.trace() - electrons) for m in (a, b)) > 1e-6:
        raise ValueError("Wrong particle count")
    occupations = np.linalg.eigvalsh([a, b])
    if occupations.min() < -1e-7 or occupations.max() > 2 + 1e-7:
        raise ValueError("Unphysical occupation")
    distance = float(np.linalg.norm(a - b))
    return dict(
        density_difference=distance,
        relative_difference=float(distance / np.linalg.norm(a)),
        largest_occupation_difference=float(np.max(abs(occupations[0] - occupations[1]))),
    )


def compare(path, root, folder):
    from pyscf import gto

    recipe = read(path.with_suffix(".json"))
    files = recipe["inputs"]
    temp = files["kelvin"]
    label = files["key"]
    source = root / "inputs" / (label + ".json")
    src = read(source)
    settings = files["settings"]
    work = folder / f"{label}-{temp}K"
    reference = read(work / "base.json")
    rec = reference["recipe"]["protocol"]
    base_density = work / "base-density.npy"
    steps = recipe["steps"]
    if (
        files["version"] != "potential-start-v1"
        or files["offset"] != 0.0
        or files["script"] != digest(Path(potential.__file__))
        or files["helper"] != digest(Path(density.__file__))
        or files["profile"] != digest(Path(density.qm.__file__))
        or files["source"] != digest(source)
        or files["source"] != read(root / "inputs/index.json")["files"][label]
        or not converged(steps)
        or label not in (density.SMALL, *density.LARGE)
        or temp != (3000 if label == density.SMALL else 300)
        or reference["recipe"]["offset"] != 0
        or reference["recipe"]["site"] != src["topology"]["center"][0]
        or rec["source"] != files["source"]
        or rec["settings"] != settings
        or rec["version"] != "thermal-rks-density-v3"
        or rec["script"] != files["helper"]
        or rec["setup"] != digest(Path(density.original.__file__))
        or rec["electronic_kelvin"] != temp
        or not history_ok(reference, rec)
    ):
        raise ValueError("Unmatched source, solver or geometry")
    check_state(reference, rec, temp)
    mol = gto.M(
        atom=[
            (int(z), pos)
            for z, pos in zip(src["topology"]["numbers"], src["coordinates_angstrom"], strict=True)
        ],
        unit="Angstrom",
        basis=settings["basis"],
        verbose=0,
        spin=0,
        charge=0,
    )
    n = mol.nao_nr()
    validate_density(path, recipe["density"], n)
    validate_density(base_density, reference["density"], n)
    a, b = (np.load(p, allow_pickle=False) for p in (path, base_density))
    metrics = differences(mol.intor_symmetric("int1e_ovlp"), a, b, mol.nelectron)
    return dict(
        key=label,
        electronic_kelvin=temp,
        atoms=mol.natm,
        electrons=mol.nelectron,
        ao=n,
        mixer=digest(path.with_suffix(".json")),
        reference=digest(work / "base.json"),
        source=files["source"],
        initial=files["initial"],
        steps=len(steps),
        potential_residual=steps[-1]["potential"],
        density_residual=steps[-1]["density"],
        reference_density_residual=reference["errors"]["density"],
        **metrics,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--root", type=Path, default=Path("runs/electrons"))
    p.add_argument("--folder", type=Path, default=Path("runs/thermal-stationary"))
    p.add_argument("--report", type=Path, default=Path("reports/density-comparison.json"))
    args = p.parse_args()
    rows = [compare(v, args.root, args.folder) for v in args.paths]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Repeated state")
    atomic_json(args.report, dict(version="density-comparison-v1", results=rows))
    for r in rows:
        print(r["key"], r["density_difference"], r["largest_occupation_difference"])
