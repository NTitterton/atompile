"""Fixed nuclear geometries with 300 K electronic occupations and free energy checks."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import contact
from .fetch import atomic_json, digest

ROOT = Path("artifacts/atompile/thermal")
CONTACTS = Path("artifacts/atompile/contacts")
REPORT = Path("reports/thermal-size.json")
CONTROL = "h15558-1-damped"
NAME = "interface_fermi"
STEP = 0.002
KB = 8.617333262145179e-5
STATES = {"base": 0.0, "minus": -STEP, "plus": STEP}
TEXT, INT, REAL = contact.TEXT, contact.INT, contact.REAL
TABLE = pa.schema(
    dict(
        **contact.KEY,
        electronic_kelvin=INT,
        atom_numbers=contact.IDS,
        positions_angstrom=contact.MAT,
        center=contact.IDS,
        direction=contact.VEC,
        force_ev_a=contact.MAT,
        projected_ev_a=REAL,
        energy_ev=REAL,
        free_energy_ev=REAL,
        entropy_kb=REAL,
        gap_ev=REAL,
        frontier_occupation=contact.VEC,
        dispersion_ev=REAL,
        net_force_ev_a=REAL,
        step_angstrom=REAL,
        negative_step_free_ev=REAL,
        positive_step_free_ev=REAL,
        central_ev_a=REAL,
        internal_slope_ev_a=REAL,
        error_ev_a=REAL,
        integer_reference_ev_a=REAL,
        integer_sha256=TEXT,
        model_orbitals=INT,
        solver_sha256=TEXT,
        density_sha256=TEXT,
        settings=TEXT,
    )
)


def cases():
    return [(key, 300) for key in sorted(contact.keyset())] + [(CONTROL, 3000)]


def states(row, temperature):
    return {name: f"{row}-{temperature}K-{name}.json" for name in STATES}


def check_state(data, protocol, temperature):
    eps = {
        "energy_ha": 1e-8,
        "free_ha": 1e-10,
        "particle": 1e-7,
        "orbital": 1e-4,
        "occupation": 1e-4,
        "density": 1e-4,
    }
    e = data["errors"]
    occ = np.asarray(data["frontier_occupation"])
    last = data["inner_iterations"][-1]
    if (
        not 1 <= len(data["inner_iterations"]) <= 80
        or any(row[0] != j for j, row in enumerate(data["inner_iterations"], 1))
        or not 0 <= last[2] < 3e-7
        or last[3] is None
        or not 0 <= last[3] < 5e-7
        or not math.isfinite(data["energy_ev"] + data["free_energy_ev"] + data["dispersion_ev"])
        or not data["gap_ev"] >= 0
        or not data["entropy_kb"] >= 0
        or not math.isclose(
            data["energy_ev"] - temperature * KB * data["entropy_kb"],
            data["free_energy_ev"],
            abs_tol=1e-8,
            rel_tol=0,
        )
        or set(e) != set(eps)
        or any(not 0 <= e[k] < limit for k, limit in eps.items())
        or occ.shape != (4,)
        or not np.all((occ >= 0) & (occ <= 2))
        or not np.all(np.diff(occ) < 1e-8)
        or protocol["kb_ev_k"] != KB
        or protocol["electronic_kelvin"] != temperature
    ):
        raise ValueError("Unverified stationary electronic state")


def entry(geometry, reference, temp, records, hashes):
    key = geometry["fragment"]
    base = records["base"]
    p = base["recipe"]["protocol"]
    cfg = p["settings"]
    h, _, carbon = geometry["center"]
    x = np.asarray(geometry["positions_angstrom"])
    n = {1: 30, 2: 57, 3: 115}[geometry["shell"]]
    if (
        x.shape != (n, 3)
        or not np.isfinite(x).all()
        or len(geometry["atom_numbers"]) != n
        or geometry["atom_numbers"][h] != 1
        or geometry["atom_numbers"][carbon] != 6
        or key != f"h{geometry['contact']}-{geometry['shell']}-{geometry['preparation']}"
        or geometry["split"] != contact.SPLIT
        or geometry["method"] != "airebo"
        or reference is not None
        and reference["fragment"] != key
    ):
        raise ValueError("Different reference fragment")
    axis = x[h] - x[carbon]
    axis /= np.linalg.norm(axis)
    if (
        p["source"] != geometry["input_sha256"]
        or p["version"] != "thermal-rks-density-v3"
        or p["max_steps"] != 80
        or p["gradient_tolerance"] != 3e-7
        or p["free_tolerance"] != 1e-10
        or cfg["model"] != "RKS PBE-D3(BJ)"
        or cfg["functional"] != "pbe,pbe"
        or cfg["basis"] != "def2-svp"
        or cfg["auxbasis"] != "def2-universal-jfit"
        or cfg["spin"]
        or cfg["charge"]
        or cfg["atm"]
        or not cfg["grid_response"]
        or cfg["grid"] != 1
        or (
            reference is not None
            and (reference["input_sha256"] != p["source"] or reference["method"] != contact.PBE)
        )
        or not np.allclose(axis, geometry["direction"], atol=1e-10, rtol=0)
    ):
        raise ValueError("Different geometry, method or central direction")
    for state, offset in STATES.items():
        data = records[state]
        if (
            data["recipe"] != dict(protocol=p, site=h, offset=offset)
            or data["ao"] != base["ao"]
            or data["ao"] < len(x)
        ):
            raise ValueError("Different displacement or basis")
        check_state(data, p, temp)
    force = np.asarray(base["forces_ev_a"])
    f = base["projected_force_ev_a"]
    if (
        force.shape != x.shape
        or not np.isfinite(force).all()
        or not math.isclose(float(force[h] @ axis), f, abs_tol=1e-9, rel_tol=0)
        or not math.isclose(
            float(np.linalg.norm(force.sum(0))), base["net_force_ev_a"], abs_tol=1e-9, rel_tol=0
        )
        or not 0 <= base["net_force_ev_a"] < 0.005
    ):
        raise ValueError("Gradient or force balance mismatch")

    def slope(field):
        return (records["minus"][field] - records["plus"][field]) / (2 * STEP)

    diff = slope("free_energy_ev")
    if not abs(f - diff) < 0.005:
        raise ValueError("Free energy derivative mismatch")
    return dict(
        split="diagnostic",
        fragment=key,
        method="pbe-d3bj-fermi",
        electronic_kelvin=temp,
        **{
            name: geometry[name]
            for name in (
                "contact",
                "preparation",
                "shell",
                "input_sha256",
                "atom_numbers",
                "positions_angstrom",
                "center",
                "direction",
            )
        },
        result_sha256=hashes["base"],
        force_ev_a=force.tolist(),
        projected_ev_a=f,
        **{
            name: base[name]
            for name in (
                "energy_ev",
                "free_energy_ev",
                "entropy_kb",
                "dispersion_ev",
                "gap_ev",
                "frontier_occupation",
                "net_force_ev_a",
            )
        },
        step_angstrom=STEP,
        negative_step_free_ev=records["minus"]["free_energy_ev"],
        positive_step_free_ev=records["plus"]["free_energy_ev"],
        central_ev_a=diff,
        internal_slope_ev_a=slope("energy_ev"),
        error_ev_a=abs(diff - f),
        integer_reference_ev_a=reference["projected_ev_a"] if reference else None,
        integer_sha256=reference["result_sha256"] if reference else None,
        model_orbitals=base["ao"],
        solver_sha256=p["script"],
        density_sha256=base["density"],
        settings=json.dumps(cfg, sort_keys=True),
    )


def reconstruct(folder, contacts):
    raw = contacts / "interface_forces.parquet"
    anchor = contact.load(contacts / "manifest.json")["files"]["interface_forces"]
    if anchor["sha256"] != digest(raw):
        raise ValueError("Different integer force table")
    data = pq.ParquetFile(raw).read().to_pylist()
    if len({(r["fragment"], r["method"]) for r in data}) != len(data):
        raise ValueError("Duplicate fragment")
    geometry = {r["fragment"]: r for r in data if r["method"] == "airebo"}
    references = {r["fragment"]: r for r in data if r["method"] == contact.PBE}
    if set(geometry) != contact.keyset() or set(references) != contact.profile_keys():
        raise ValueError("Expected the full contact benchmark with two integer shells")
    rows = []
    files = {}
    for key, temp in cases():
        paths = states(key, temp)
        records = {k: contact.load(folder / f) for k, f in paths.items()}
        hashes = {k: digest(folder / f) for k, f in paths.items()}
        files.update({f: hashes[k] for k, f in paths.items()})
        rows.append(entry(geometry[key], references.get(key), temp, records, hashes))
    for label in ("solver_sha256", "settings"):
        if len({row[label] for row in rows}) != 1:
            raise ValueError("Mixed electronic methods")
    return rows, files


def summarize(rows):
    index = {(r["fragment"], r["electronic_kelvin"]): r for r in rows}
    if len(index) != len(rows) or set(index) != set(cases()):
        raise ValueError("Incomplete size comparison")
    contrasts = {}
    for atom in (15558, 15703):
        for state in ("damped", "opened"):
            all_sizes = [index[f"h{atom}-{level}-{state}", 300] for level in (1, 2, 3)]
            f = [r["projected_ev_a"] for r in all_sizes]
            ints = [r["integer_reference_ev_a"] for r in all_sizes[:2]]
            contrasts[f"h{atom}-{state}"] = dict(
                sizes=[30, 57, 115],
                projection_ev_a=f,
                integer_ev_a=ints,
                occupation_change_ev_a=[x - y for x, y in zip(f[:2], ints, strict=True)],
                change_57_minus_30_ev_a=f[1] - f[0],
                change_115_minus_57_ev_a=f[2] - f[1],
                gap_ev=[r["gap_ev"] for r in all_sizes],
                error_ev_a=[r["error_ev_a"] for r in all_sizes],
            )
    return dict(
        version="contact-size-v1",
        electronic_kelvin=300,
        step_angstrom=STEP,
        states=len(rows) * 3,
        control_3000_minus_300_ev_a=index[CONTROL, 3000]["projected_ev_a"]
        - index[CONTROL, 300]["projected_ev_a"],
        max_error_ev_a=max(r["error_ev_a"] for r in rows),
        cases=contrasts,
    )


def validate(folder, contacts=CONTACTS):
    info = contact.load(folder / "manifest.json")
    rows, files = reconstruct(folder, contacts)
    file = folder / (NAME + ".parquet")
    if (
        digest(file) != info["sha256"]
        or info["files"] != files
        or info["report"] != summarize(rows)
        or not pq.ParquetFile(file).read().equals(pa.Table.from_pylist(rows, schema=TABLE))
    ):
        raise ValueError("Different thermal comparison")
    return info


def build(root, dest=ROOT, contacts=CONTACTS):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "thermal"
        folder.mkdir()
        for key, temp in cases():
            for tag, name in states(key, temp).items():
                shutil.copyfile(root / f"{key}-{temp}K" / (tag + ".json"), folder / name)
        rows, files = reconstruct(folder, contacts)
        file = folder / (NAME + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows, schema=TABLE), file, compression="zstd")
        info = dict(report=summarize(rows), files=files, sha256=digest(file))
        atomic_json(folder / "manifest.json", info)
        validate(folder, contacts)
        folder.rename(dest)
        return info["report"]


def add_release(pkg, folder, contacts):
    info = validate(folder, contacts)
    pkg.table(
        NAME, "diagnostic", folder / (NAME + ".parquet"), rows=len(cases()), sha256=info["sha256"]
    )
    for name, sha in info["files"].items():
        pkg.add(folder / name, "provenance/thermal/" + name, sha256=sha)
    pkg.add(folder / "manifest.json", "provenance/thermal/manifest.json")
