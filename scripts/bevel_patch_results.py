"""Check identities, geometry and force derivatives for the cold fragment panel."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import bevel_patch_checks as extra
import bevel_patches as base
import numpy as np

from atompile.fetch import digest
from nanollm import lammps
from nanollm.bevel import forcecheck as fc
from nanollm.bevel import patches, relaxed
from nanollm.gears import fragments, stationary
from nanollm.gears.mount_report import compare_lock
from nanollm.gears.tournament import fingerprint, save

PBE = "pbe-def2-svp-1"
GRID = "pbe-def2-svp-2"
BASIS = "pbe-def2-tzvp-1"
METHODS = ("airebo", "xtb", "aimnet", "aimnet-dsf", PBE, GRID, BASIS)
REPORT = Path("reports/bevel-patches.json")
ARCHIVE = Path("reports/bevel-patch-data.json.gz")
GEOMETRIES = [f"{name}-{i}" for name in ("tooth", "core") for i in range(1, 7)]


def names(key):
    d = int(key.split("-")[1])
    return METHODS if d == 2 else METHODS[:-2] if d <= 3 else METHODS[:4]


def numbers(raw, shape):
    a = np.asarray(raw, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Missing or nonfinite measurement")
    return a


def load(root, *, partial=False):
    # Do not scoop up arbitrary files when building a public archive.
    files = [
        "inputs/index",
        *["inputs/" + key for key in GEOMETRIES],
        *(
            f"{model}/{key}-{pos}"
            for key in GEOMETRIES
            for model in names(key)
            for pos in ("mid", "minus", "plus")
        ),
        *(
            f"counterpoise/{key}-{side}-{pos}"
            for key in extra.COUNTERPOISE
            for side in ("input", "output")
            for pos in ("minus", "plus")
        ),
        *(
            f"slopes/{tag}-{k:+d}"
            for tag in ("xtb", "xtb-tight", "aimnet")
            for k in (0, 1, -1, 2, -2, 4, -4, 8, -8)
        ),
    ]
    out = {}
    for name in files:
        path = root / (name + ".json")
        if partial and not path.exists():
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing regular input {name}")
        out[name] = json.loads(path.read_bytes())
    return out


def check_inputs(book, db):
    cfg = base.settings()
    proof = book["inputs/index"]
    frame = next(r for r in relaxed.frames(db, offset=1144) if r.info["state_id"] == cfg["state"])
    if (
        proof["protocol"] != base.PIN
        or proof["source"] != frame.info
        or proof["source"]["array_sha256"] != cfg["sha256"]
        or db.sha256 != cfg["source"]
        or proof["code"]
        != {v.name: digest(v) for v in map(lambda m: Path(m.__file__), (patches, fragments, fc))}
        or set(proof["files"]) != set(GEOMETRIES)
    ):
        raise ValueError("Different parent control")
    for key, pin in proof["files"].items():
        name, depth = key.split("-")
        source = book["inputs/" + key]
        raw = json.dumps(source, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if hashlib.sha256(raw.encode()).hexdigest() != pin:
            raise ValueError("Changed fragment")
        compare_lock(source, patches.patch(cfg, name, int(depth), frame.positions))


def verify_method(model, recipe):
    method = model.split("-")[0]
    if recipe["protocol"] != base.PIN or recipe["driver"] != digest(Path(base.__file__)):
        raise ValueError("Unexpected patch engine")
    if method == "aimnet":
        reference = json.loads(fc.CALIBRATION.read_bytes())["source"]
        if recipe["engine"] != reference or recipe["model"] != model:
            raise ValueError("Different neural implementation")
    elif method == "airebo":
        if (
            recipe["engine"] != digest(Path(stationary.__file__))
            or recipe["template"] != digest(Path(lammps.__file__))
            or recipe["potential"] != lammps.POTENTIAL_SHA256
            or len(recipe["library"]) != 64
        ):
            raise ValueError("Different LAMMPS implementation")
    else:
        if recipe["engine"] != digest(Path(base.__file__).with_name("cluster_energy.py")):
            raise ValueError("Changed electronic calculation")
        cfg = recipe["settings"]
        expected = dict(method=method, spin=0, charge=0, max_cycle=150)
        if method == "xtb":
            expected.update(model="GFN2-xTB", accuracy=0.1)
        else:
            expected.update(
                model="RKS PBE-D3(BJ)",
                functional="pbe,pbe",
                basis="def2-tzvp" if model == BASIS else "def2-svp",
                auxbasis="def2-universal-jfit",
                grid=2 if model == GRID else 1,
                conv_tol=1e-9,
                atm=False,
                grid_response=True,
                memory_mb=1800,
            )
        if (
            cfg != dict(expected, packages=cfg["packages"])
            or not cfg["packages"]
            or abs(recipe["hartree"] - 27.211386245981) > 1e-7
            or abs(recipe["bohr"] - 0.52917721054) > 1e-9
        ):
            raise ValueError("Changed electronic settings")


def quantities(spec, mid, minus, plus, h, members, limit):
    z, x, axis, ids = base.records(spec)
    n = len(z)
    e = np.array([numbers(entry["energy_ev"], (members,)) for entry in (mid, minus, plus)])
    f = numbers(mid["force_ev_a"], (members, n, 3))
    v = f[:, ids].sum(axis=1)
    a = v @ axis
    slope = (e[1] - e[2]) / (2 * h)
    difference = np.abs(slope - a)
    failed = np.flatnonzero(difference > limit).tolist()
    # Keep all values visible. Suppress interpretation of the ensemble at
    # boundaries with any failed member. No post hoc subset averaging.
    result = dict(
        atoms=n,
        members=members,
        analytic_ev_a=a.tolist(),
        from_energy_ev_a=slope.tolist(),
        projected_ev_a=float(a.mean()),
        vector_ev_a=v.tolist(),
        length_ev_a=float(np.linalg.norm(v.mean(0))),
        member_length_ev_a=np.linalg.norm(v, axis=1).tolist(),
        errors_ev_a=difference.tolist(),
        max_error_ev_a=float(difference.max()),
        limit_ev_a=limit,
        failed_members=failed,
        interpret=not failed,
    )
    if "gap_ev" in mid:
        gap = numbers([k["gap_ev"] for k in (mid, minus, plus)], (3,))
        if min(gap) <= 0 or any(
            k["ao"] != mid["ao"] or not 1 <= k["cycles"] <= 150 or k["points"] <= 0
            for k in (mid, minus, plus)
        ):
            raise ValueError("Unresolved orbital gap or force")
        d = numbers(mid["dispersion_force_ev_a"], (n, 3))[ids].sum(axis=0) @ axis
        finite = (minus["dispersion_ev"] - plus["dispersion_ev"]) / (2 * h)
        result.update(
            min_gap_ev=float(min(gap)),
            dispersion_ev_a=float(d),
            dispersion_from_energy_ev_a=finite,
            electronic_ev_a=float(a[0] - d),
        )
    if "net_charge_e" in mid:
        for r in (mid, minus, plus):
            numbers(r["net_charge_e"], (members,))
            numbers(r["max_charge_e"], (members,))
        result["peak_abs_charge_e"] = mid["max_charge_e"]
    return result


def panel(book, key, model):
    h = base.settings()["spacing_angstrom"]
    spec = book["inputs/" + key]
    pin = book["inputs/index"]["files"][key]
    entries = []
    recipe = None
    for pos, step in (("mid", 0.0), ("minus", -h), ("plus", h)):
        row = book[f"{model}/{key}-{pos}"]
        pbe = model.startswith("pbe-")
        if (
            (pos == "mid") != ("force_ev_a" in row)
            or any(
                (name in row) != pbe
                for name in ("gap_ev", "cycles", "points", "ao", "dispersion_ev")
            )
            or (pbe and pos == "mid") != ("dispersion_force_ev_a" in row)
            or any(
                (name in row) != model.startswith("aimnet")
                for name in ("net_charge_e", "max_charge_e")
            )
        ):
            raise ValueError("Unexpected method outputs")
        if recipe is None:
            recipe = {k: v for k, v in row["recipe"].items() if k not in ("step", "key", "origin")}
            verify_method(model, recipe)
        if row["recipe"] != dict(recipe, step=step, key=key, origin=pin):
            raise ValueError("Changed geometry, method or direction")
        entries.append(row)
    method = model.split("-")[0]
    limit = base.settings()["checks"]["max_error_ev_a"][method]
    return recipe, quantities(spec, *entries, h, 4 if method == "aimnet" else 1, limit)


def sensitivity(book, recipes):
    results = {}
    pins = book["inputs/index"]["files"]
    for tag in ("xtb", "xtb-tight", "aimnet"):
        engine = tag.split("-")[0]
        method = dict(recipes[engine])
        if tag == "xtb-tight":
            method["settings"] = dict(method["settings"], accuracy=0.01)
        key = extra.DIAGNOSTICS[engine]
        spec = book["inputs/" + key]
        receipt = dict(
            key=key,
            protocol=base.PIN,
            origin=pins[key],
            extra=digest(Path(extra.__file__)),
            method=method,
        )
        values = {}
        for k in (0, 1, 2, 4, 8, -1, -2, -4, -8):
            z = book[f"slopes/{tag}-{k:+d}"]
            if z["recipe"] != dict(receipt, step=k * 0.001):
                raise ValueError("Changed diagnostic displacement")
            values[k] = z
        stats = {}
        for i, h in enumerate(extra.STEPS):
            k = round(h * 1000)
            limit = base.settings()["checks"]["max_error_ev_a"][engine]
            q = quantities(
                spec, values[0], values[-k], values[k], h, 4 if engine == "aimnet" else 1, limit
            )
            stats[str(i)] = dict(step_angstrom=h, **q)
        results[tag] = stats
    return results


def counterpoise(book, task, model):
    key, orbital, grid = extra.designation(task)
    source = book["inputs/" + key]
    z, _, _, ids = base.records(source)
    m = f"pbe-{orbital}-{grid}"
    step = base.settings()["spacing_angstrom"]
    corr = 0.0
    sides = {}
    gaps = []
    aux = set()
    for side in ("input", "output"):
        energies = []
        for pos, h in (("minus", -step), ("plus", step)):
            record = book[f"counterpoise/{task}-{side}-{pos}"]
            original = book[f"{m}/{key}-{pos}"]
            pin = original["recipe"]["origin"]
            expected = dict(
                protocol=base.PIN,
                origin=pin,
                key=key,
                extra=digest(Path(extra.__file__)),
                model=model,
                step=h,
                real=side,
            )
            n = int(z[ids].sum()) if side == "output" else int(z.sum() - z[ids].sum())
            if (
                record["recipe"] != expected
                or record["ao"] != original["ao"]
                or record["points"] != original["points"]
                or record["electrons"] != n
                or record["gap_ev"] <= 0
                or not 1 <= record["cycles"] <= 150
            ):
                raise ValueError("Different basis, grid or electron count")
            energies.append(record["electronic_ev"])
            gaps.append(record["gap_ev"])
            aux.add(record["aux"])
        change = (energies[0] - energies[1]) / (2 * step)
        sides[side] = change
        corr -= change
    if len(aux) != 1 or min(aux) <= 0:
        raise ValueError("Inconsistent auxiliary sets")
    force = (book[f"{m}/{key}-minus"]["energy_ev"][0] - book[f"{m}/{key}-plus"]["energy_ev"][0]) / (
        2 * step
    )
    return dict(
        key=key,
        model=m,
        uncorrected_ev_a=force,
        monomers_ev_a=sides,
        adjustment_ev_a=corr,
        corrected_ev_a=force + corr,
        min_monomer_gap_ev=min(gaps),
    )


def analyze(book, db, *, partial=False):
    check_inputs(book, db)
    recipes = {}
    data = {}
    flags = []
    for key in GEOMETRIES:
        data[key] = {}
        for model in names(key):
            if partial and f"{model}/{key}-plus" not in book:
                continue
            method, result = panel(book, key, model)
            if recipes.setdefault(model, method) != method:
                raise ValueError("Methods disagree across boundaries")
            if not result["interpret"]:
                flags.append(dict(key=key, model=model, failed_members=result["failed_members"]))
            data[key][model] = result
    extra_steps = sensitivity(book, recipes)
    cp = {}
    for task in extra.COUNTERPOISE:
        key, orbital, grid = extra.designation(task)
        m = f"pbe-{orbital}-{grid}"
        if partial and (f"counterpoise/{task}-output-plus" not in book or m not in data[key]):
            continue
        cp[task] = counterpoise(book, task, recipes[m])
    return dict(
        protocol=base.PIN,
        analysis=digest(Path(__file__)),
        archive=fingerprint(book),
        primary_shell=3,
        flags=flags,
        measurements=data,
        slope_checks=extra_steps,
        counterpoise=cp,
        groups=sum(len(items) for items in data.values()),
        energy_points=sum(
            len(r.get("energy_ev", [])) + int("electronic_ev" in r) for r in book.values()
        ),
        force_vectors=sum(
            sum(len(v) for v in entry.get("force_ev_a", [])) for entry in book.values()
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--root", type=Path, default=base.ROOT)
    args = p.parse_args()
    book = json.loads(gzip.decompress(ARCHIVE.read_bytes())) if args.verify else load(args.root)
    result = analyze(book, fc.inputs())
    if args.verify:
        compare_lock(json.loads(REPORT.read_bytes()), result)
    else:
        raw = gzip.compress(
            json.dumps(book, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
        if ARCHIVE.exists() and json.loads(gzip.decompress(ARCHIVE.read_bytes())) != book:
            raise ValueError("Previous archive differs")
        if not ARCHIVE.exists():
            ARCHIVE.write_bytes(raw)
        save(REPORT, result)
    print(result["groups"], result["energy_points"], result["force_vectors"], result["flags"])


if __name__ == "__main__":
    main()
