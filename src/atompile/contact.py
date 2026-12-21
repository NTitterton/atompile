"""Local forces and constrained displacement profiles near the follower bushing."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import fragments
from nanollm.lammps import POTENTIAL_SHA256

from .fetch import atomic_json, digest

TEXT, INT, REAL = pa.string(), pa.int32(), pa.float64()
VEC = pa.list_(REAL)
MAT = pa.list_(VEC)
IDS = pa.list_(INT)
EDGES = pa.list_(IDS)
KEY = dict(
    split=TEXT,
    fragment=TEXT,
    contact=INT,
    preparation=TEXT,
    shell=INT,
    method=TEXT,
    input_sha256=TEXT,
    result_sha256=TEXT,
)
FORCES = pa.schema(
    dict(
        **KEY,
        formula=TEXT,
        source_ids=IDS,
        cap_edges=EDGES,
        atom_numbers=IDS,
        bond_index=EDGES,
        center=IDS,
        positions_angstrom=MAT,
        force_ev_a=MAT,
        direction=VEC,
        projected_ev_a=REAL,
        full_airebo_h_ev_a=VEC,
        h_to_bushing_angstrom=REAL,
        h_to_parent_angstrom=REAL,
        energy_ev=REAL,
        dispersion_ev=REAL,
        scf_gap_ev=REAL,
        net_force_ev_a=REAL,
        settings=TEXT,
        step_angstrom=REAL,
        negative_step_ev=REAL,
        positive_step_ev=REAL,
        central_ev_a=REAL,
    )
)
SCANS = pa.schema(
    dict(
        **KEY,
        offset_angstrom=REAL,
        h_position_angstrom=VEC,
        h_to_bushing_angstrom=REAL,
        energy_ev=REAL,
        relative_ev=REAL,
        projected_ev_a=REAL,
    )
)
SCHEMAS = {"interface_forces": FORCES, "interface_scans": SCANS}
SPLIT = "diagnostic"
CORE = {"pbe-def2-svp-1", "xtb", "airebo"}
PBE = "pbe-def2-svp-1"
OFFSETS = (-180, -150, -100, -50, -10, 0, 10, 50, 100, 150, 180)


def load(path):
    return json.loads(path.read_bytes())


def keyset():
    return {
        f"{name}-{k}-{pose}"
        for name in fragments.CONTACTS
        for k in [1, 2, 3]
        for pose in ("damped", "opened")
    }


def check_grid(data, central, projected, gap, *, sparse=False):
    offsets = sorted(
        {i * 0.01 for i in range(-18, 19)}
        | {
            sign * d
            for d in (1e-5, 5.0e-5, 0.0001, 0.0005, 0.001, 0.002, 0.005)
            for sign in (1, -1)
        }
    )
    if sparse:
        offsets = [v / 1000 for v in OFFSETS]
    if [r["offset_angstrom"] for r in data] != offsets:
        raise ValueError("Missing or reordered displacements")
    for row in data:
        if (
            not all(math.isfinite(x) for x in row.values())
            or abs(row["gap_angstrom"] - gap - row["offset_angstrom"]) > 1e-9
        ):
            raise ValueError("Inconsistent H displacement")
    index = {d["offset_angstrom"]: d for d in data}
    if (
        abs(index[0]["energy_ev"] - central) > 1e-6
        or abs(index[0]["force_ev_a"] - projected) > 1e-5
    ):
        raise ValueError("Displacement scan fails to reproduce the force")
    minimum = min(data, key=lambda item: item["energy_ev"])
    return index, dict(
        best_sample_angstrom=minimum["offset_angstrom"],
        boundary=minimum["offset_angstrom"] in (offsets[0], offsets[-1]),
        relative_ev=minimum["energy_ev"] - central,
    )


def derivative(step, energies, projected):
    if not step > 0 or not all(math.isfinite(x) for x in [step, *energies, projected]):
        raise ValueError("Invalid central force")
    force = (energies[0] - energies[1]) / (2 * step)
    if abs(force - projected) > 0.005:
        raise ValueError(
            f"Analytic force disagrees with energy differences by {force - projected:.5f}"
        )
    return dict(
        step_angstrom=step,
        negative_step_ev=energies[0],
        positive_step_ev=energies[1],
        central_ev_a=force,
    )


def reference(root, index, key):
    file = root / "inputs" / (key + ".json")
    sha = digest(file)
    data = load(file)
    spec = data["topology"]
    xy = np.asarray(data["coordinates_angstrom"])
    z = np.asarray(spec["numbers"])
    name = spec["contact"]
    pose = data["preparation"]
    k = spec["shell"]
    center = spec["center"]
    if (
        index["files"][key] != sha
        or key != f"{name}-{k}-{pose}"
        or k not in (1, 2, 3)
        or xy.shape != (len(z), 3)
        or not np.isfinite(xy).all()
        or not np.isin(z, [1, 6]).all()
        or z.sum() % 2
        or len(spec["source"]) + len(spec["caps"]) != len(z)
        or [spec["source"][i] for i in center] != list(fragments.CONTACTS[name])
        or list(z[center]) != [1, 6, 6]
        or sorted(set(spec["source"])) != spec["source"]
    ):
        raise ValueError("Wrong capped geometry")
    graph, _ = fragments.neighbors(z, spec["edges"])
    h, parent, near = center
    n = len(spec["source"])
    for i, (a, _) in enumerate(spec["caps"], n):
        atom = spec["source"].index(a)
        if (
            graph[i] != {atom}
            or z[i] != 1
            or abs(np.linalg.norm(xy[i] - xy[atom]) - fragments.LENGTH) > 1e-8
        ):
            raise ValueError("Bad boundary cap")
    if graph[h] != {parent} or near in graph[h]:
        raise ValueError("Wrong central site")
    return data, sha, xy, fragments.outward(xy, spec)


def second_order(ent, config_hash):
    """Check the Newton solution against the unshifted energy and orbital gradient."""
    info = ent["recipe"]
    expected = dict(
        version="newton-scf-1",
        guess_grid=0,
        guess_shift_hartree=0.35,
        guess_steps=12,
        max_macro=14,
        max_inner=8,
        convergence=1e-10,
        gradient_tolerance=5e-6,
        residual_limit=1e-4,
        config_script=config_hash,
    )
    steps = ent["history"]
    if (
        info["retry"] != expected
        or info["script"] != digest(Path("scripts/cluster_newton.py"))
        or info["settings"]["method"] != "pbe"
        or info["settings"]["grid"] != 1
        or info["settings"]["basis"] != "def2-svp"
        or not 1 <= ent["cycles"] <= expected["max_macro"]
        or [r["cycle"] for r in steps] != list(range(1, ent["cycles"] + 1))
        or any(
            not math.isfinite(r["energy_hartree"]) or not 0 <= r["gradient"] < math.inf
            for r in steps
        )
        or not 0 < ent["gap_ev"] < math.inf
        or not 0 <= ent["orbital_residual"] <= expected["residual_limit"]
        or not 0 <= ent["energy_check_hartree"] <= 1e-8
        or not abs(
            steps[-1]["energy_hartree"] * info["hartree_ev"]
            + ent["dispersion_ev"]
            - ent["energy_ev"]
        )
        <= 1e-6
    ):
        raise ValueError("Invalid second-order SCF")
    return dict(
        solver=expected,
        script=info["script"],
        cycles=ent["cycles"],
        history=steps,
        orbital_residual=ent["orbital_residual"],
        energy_check_hartree=ent["energy_check_hartree"],
        gap_ev=ent["gap_ev"],
    )


def control_check(root, entry):
    """Replay the H15558 comparison to a separate shifted solve at −0.15 Å."""
    control = root / "newton-control.json"
    key = "h15558-1-damped"
    ref = root / ("line-" + PBE) / key / "-150.json"
    sha = digest(root / "inputs" / (key + ".json"))
    if (
        digest(control) != entry["control_sha256"]
        or "-3-" not in entry["recipe"]["key"]
        or entry["recipe"]["offset_angstrom"] != 0
    ):
        raise ValueError("Wrong second-order control")
    a = calculated(control, key, sha, -0.15, PBE)
    b = calculated(ref, key, sha, -0.15, PBE)
    if (
        a["recipe"]["retry"] != entry["recipe"]["retry"]
        or a["recipe"]["settings"] != entry["recipe"]["settings"]
        or b["recipe"]["settings"] != entry["recipe"]["settings"]
        or b["recipe"]["retry"]["version"] != "shifted-scf-1"
        or a["control"]["reference"] != digest(ref)
    ):
        raise ValueError("Changed second-order control protocols")
    x, y = (np.asarray(r["forces_ev_a"]) for r in (a, b))
    if x.shape != (30, 3) or x.shape != y.shape:
        raise ValueError("Wrong control system")
    error = float(abs(x - y).max())
    delta = abs(a["energy_ev"] - b["energy_ev"])
    if (
        not error <= 1e-4
        or not delta <= 1e-6
        or error != a["control"]["max_force_error_ev_a"]
        or delta != a["control"]["energy_error_ev"]
    ):
        raise ValueError("Inconsistent second-order control")
    return dict(
        sha256=digest(control), source=sha, **a["control"], orbital_residual=a["orbital_residual"]
    )


def recovery(ent):
    """A rescue must pass an unshifted final check."""
    info = ent["recipe"]
    original = digest(Path("scripts/cluster_energy.py"))
    if "retry" not in info:
        if info["script"] != original:
            raise ValueError("Changed electronic solver")
        return None
    if info["retry"].get("version") == "newton-scf-1":
        return second_order(ent, original)
    expected = dict(
        version="shifted-scf-1",
        level_shift_hartree=0.12,
        diis_space=16,
        convergence=1e-11,
        gradient_tolerance=1e-6,
        residual_limit=1e-4,
        config_script=original,
    )
    if (
        info["retry"] != expected
        or info["script"] != digest(Path("scripts/cluster_retry.py"))
        or info["settings"]["method"] != "pbe"
        or not 0 <= ent["orbital_residual"] <= expected["residual_limit"]
    ):
        raise ValueError("Invalid SCF retry")
    return dict(
        solver=expected,
        script=info["script"],
        cycles=ent["cycles"],
        orbital_residual=ent["orbital_residual"],
    )


def calculated(path, key, sha, offset, method):
    ent = load(path)
    info = ent["recipe"]
    cfg = info["settings"]
    recovery(ent)
    if (
        info["key"] != key
        or info["source"] != sha
        or info["offset_angstrom"] != offset
        or cfg["spin"]
        or cfg["charge"]
        or not math.isfinite(ent["energy_ev"])
        or not 0.5291 < info["bohr_angstrom"] < 0.5292
        or not 27.21 < info["hartree_ev"] < 27.22
    ):
        raise ValueError("Mismatched force calculation")
    if method == "xtb":
        if cfg["model"] != "GFN2-xTB" or cfg["accuracy"] != 0.1:
            raise ValueError("Unexpected tight-binding method")
    elif (
        f"pbe-{cfg['basis']}-{cfg['grid']}" != method
        or cfg["functional"] != "pbe,pbe"
        or cfg["atm"]
        or not cfg["grid_response"]
        or not 0 < ent["cycles"] <= cfg["max_cycle"]
        or not math.isfinite(ent["gap_ev"])
    ):
        raise ValueError("Wrong density functional result")
    return ent


def read_one(root, index, key, method):
    data, sha, x, unit = reference(root, index, key)
    t = data["topology"]
    h, parent, near = t["center"]
    gap = float(np.linalg.norm(x[h] - x[near]))
    entry = {}
    if method == "airebo":
        entry = dict(energy_ev=data["airebo_ev"], forces_ev_a=data["airebo_forces_ev_a"])
        result_sha = sha
        cfg = dict(method=method, force_field=POTENTIAL_SHA256, library=index["library"])
    else:
        path = root / method / (key + ".json")
        entry = calculated(path, key, sha, 0.0, method)
        result_sha = digest(path)
        cfg = entry["recipe"]["settings"]
    force = np.asarray(entry["forces_ev_a"])
    if force.shape != x.shape or not np.isfinite(force).all():
        raise ValueError("Invalid atom force array")
    projected = float(force[h] @ unit)
    energy = entry["energy_ev"]
    residual = float(np.linalg.norm(force.sum(0)))
    if abs(projected - entry.get("projected_h_ev_a", projected)) > 1e-8 or residual > 0.005:
        raise ValueError(f"Projection mismatch or net force too large {residual:g}")
    base = dict(
        split=SPLIT,
        fragment=key,
        contact=t["source"][h],
        preparation=data["preparation"],
        shell=t["shell"],
        method=method,
        input_sha256=sha,
        result_sha256=result_sha,
    )
    scans = []
    supplementary = {}
    if "retry" in entry.get("recipe", {}):
        supplementary["retry"] = recovery(entry)
        if entry["recipe"]["retry"]["version"] == "newton-scf-1":
            supplementary["retry"]["control"] = control_check(root, entry)
    difference = {}
    if method in ("xtb", "airebo"):
        file = root / ("line-" + method) / (key + ".json")
        record = load(file)
        params = record["recipe"]
        if (
            params["input"] != sha
            or params["key"] != key
            or params["code"] != digest(Path("scripts/cluster_line.py"))
            or not np.allclose(unit, record["unit"], rtol=0, atol=1e-10)
            or record["settings"]["method"] != method
            or (
                method == "xtb"
                and (
                    params["companion"] != digest(Path("scripts/cluster_energy.py"))
                    or record["settings"] != cfg
                )
            )
            or (
                method == "airebo"
                and (
                    record["settings"]["potential"] != POTENTIAL_SHA256
                    or record["settings"]["library"] != index["library"]
                )
            )
        ):
            raise ValueError("Wrong displacement protocol")
        samples = record["data"]
        by_step, summary = check_grid(samples, energy, projected, gap)
        supplementary["scan"] = dict(**summary, sha256=digest(file))
        for s in samples:
            scans.append(
                dict(
                    **{**base, "result_sha256": supplementary["scan"]["sha256"]},
                    offset_angstrom=s["offset_angstrom"],
                    h_position_angstrom=(x[h] + unit * s["offset_angstrom"]).tolist(),
                    h_to_bushing_angstrom=s["gap_angstrom"],
                    energy_ev=s["energy_ev"],
                    relative_ev=s["energy_ev"] - energy,
                    projected_ev_a=s["force_ev_a"],
                )
            )
        step = 1e-5 if method == "airebo" else 0.002
        energies = [by_step[d]["energy_ev"] for d in (-step, step)]
        difference = derivative(step, energies, projected)
    if method != "airebo":
        sides = [root / method / (key + suffix + ".json") for suffix in ("-minus", "-plus")]
        if any(p.exists() for p in sides):
            energies = []
            for path, offset in zip(sides, (-0.002, 0.002), strict=True):
                sample = calculated(path, key, sha, offset, method)
                if sample["recipe"]["settings"] != cfg:
                    raise ValueError("Method changed for finite differences")
                energies.append(sample["energy_ev"])
            test = derivative(0.002, energies, projected)
            if difference and abs(test["central_ev_a"] - difference["central_ev_a"]) > 1e-6:
                raise ValueError("Independent displacement changed")
            difference = test
            supplementary["offset_sha256"] = [digest(p) for p in sides]
    if difference:
        supplementary["force_check_error_ev_a"] = abs(projected - difference["central_ev_a"])
    spec = dict(
        h_to_bushing_angstrom=gap,
        h_to_parent_angstrom=float(np.linalg.norm(x[h] - x[parent])),
        projected_ev_a=projected,
        energy_ev=energy,
        net_force_ev_a=residual,
        dispersion_ev=entry.get("dispersion_ev"),
        scf_gap_ev=entry.get("gap_ev"),
    )
    row = dict(
        **base,
        formula=t["formula"],
        source_ids=t["source"],
        cap_edges=t["caps"],
        atom_numbers=t["numbers"],
        bond_index=t["edges"],
        center=t["center"],
        positions_angstrom=x.tolist(),
        force_ev_a=force.tolist(),
        direction=unit.tolist(),
        full_airebo_h_ev_a=data["full_h_ev_a"],
        settings=json.dumps(cfg, sort_keys=True),
        **spec,
        **difference,
    )
    return row, scans, dict(**spec, **supplementary, formula=t["formula"], sha256=result_sha)


def requirements(pbe_shells=3):
    """Each method must cover a whole balanced panel, including both preparations."""
    if type(pbe_shells) is not int or pbe_shells not in (2, 3):
        raise ValueError("Use two or three complete PBE shells")
    data = {k: sorted(keyset()) for k in sorted(CORE)}
    if pbe_shells == 2:
        data[PBE] = sorted(profile_keys())
    return data


def coverage(pbe_shells):
    omitted = sorted(keyset() - set(requirements(pbe_shells)[PBE]))
    return dict(
        pbe_shells=pbe_shells,
        omitted_pbe=omitted,
        reason=(
            "The 115-atom integer-occupation panel is incomplete. "
            "Exclude this entire shell from paired comparisons."
            if omitted
            else None
        ),
    )


def profile_keys():
    return {k for k in keyset() if "-3-" not in k}


def profile(root, row):
    """Validate all signed DFT displacements against the reference center and settings."""
    key = row["fragment"]
    xyz = np.asarray(row["positions_angstrom"])
    h, _, near = row["center"]
    axis = np.asarray(row["direction"])
    folder = root / ("line-" + PBE) / key
    code = digest(Path("scripts/cluster_profile.py"))
    retries = {}
    if row["method"] != PBE or key not in profile_keys():
        raise ValueError("Wrong fragment for DFT displacement")
    scans = []
    rows = []
    for step in OFFSETS:
        shift = step / 1000
        site = xyz[h] + shift * axis
        gap = float(np.linalg.norm(site - xyz[near]))
        if step:
            path = folder / f"{step:+04d}.json"
            rec = calculated(path, key, row["input_sha256"], shift, PBE)
            cfg = rec["recipe"]
            used = code
            if "retry" in cfg:
                retries[str(step)] = recovery(rec)
                used = cfg["script"]
            if (
                cfg["profile"] != used
                or cfg["center"] != row["result_sha256"]
                or cfg["settings"] != json.loads(row["settings"])
                or not np.allclose(site, rec["h_angstrom"], atol=1e-10, rtol=0)
                or not math.isfinite(rec["gap_angstrom"])
                or abs(gap - rec["gap_angstrom"]) > 1e-9
            ):
                raise ValueError("Wrong displacement geometry or settings")
            f = np.asarray(rec["forces_ev_a"])
            if f.shape != xyz.shape or not np.isfinite(f).all() or np.linalg.norm(f.sum(0)) > 0.005:
                raise ValueError("Invalid PBE gradient")
            force = float(f[h] @ axis)
            if (
                not math.isfinite(rec["projected_h_ev_a"])
                or abs(rec["projected_h_ev_a"] - force) > 1e-8
            ):
                raise ValueError("Wrong displacement projection")
            energy = rec["energy_ev"]
            sha = digest(path)
        else:
            force = row["projected_ev_a"]
            energy = row["energy_ev"]
            sha = row["result_sha256"]
        scans.append(
            dict(offset_angstrom=shift, gap_angstrom=gap, energy_ev=energy, force_ev_a=force)
        )
        rows.append(
            dict(
                **{name: row[name] for name in KEY if name != "result_sha256"},
                result_sha256=sha,
                offset_angstrom=shift,
                h_position_angstrom=site.tolist(),
                h_to_bushing_angstrom=gap,
                energy_ev=energy,
                relative_ev=energy - row["energy_ev"],
                projected_ev_a=force,
            )
        )
    _, stats = check_grid(
        scans, row["energy_ev"], row["projected_ev_a"], row["h_to_bushing_angstrom"], sparse=True
    )
    if retries:
        stats["retries"] = retries
    stats["measurements"] = [
        dict(
            offset_angstrom=r["offset_angstrom"],
            result_sha256=r["result_sha256"],
            relative_ev=r["relative_ev"],
            projected_ev_a=r["projected_ev_a"],
        )
        for r in rows
    ]
    return rows, stats


def build(root, dest, *, pilot=False, extra=(), profiles=False, pbe_shells=3):
    if pilot and profiles:
        raise ValueError("A pilot excludes electronic structure gradients")
    src = root / "inputs" / "index.json"
    index = load(src)
    if (
        set(index["files"]) != keyset()
        or index["method"] != POTENTIAL_SHA256
        or index["code"] != digest(Path(fragments.__file__))
        or index["builder"] != digest(Path("scripts/cluster_geometries.py"))
        or index["version"] != "capped-v1"
    ):
        raise ValueError("Unexpected fragment set")
    if dest.exists():
        raise FileExistsError("Use a fresh table directory")
    methods = requirements(pbe_shells)
    for name in extra:
        if name in methods or name not in {"pbe-def2-svp-2", "pbe-def2-tzvp-1"}:
            raise ValueError("Unexpected sensitivity method")
        methods[name] = sorted(k for k in keyset() if "-2-" in k)
    rows = {k: [] for k in SCHEMAS}
    reports = {}
    origins = {}
    settings = {}
    for method, keys in methods.items():
        out = reports[method] = {}
        for key in keys:
            if pilot and method not in ("airebo", "xtb"):
                continue
            frame, scan, comparison = read_one(root, index, key, method)
            if profiles and method == PBE and key in profile_keys():
                scan, comparison["scan"] = profile(root, frame)
            origin = load(root / "inputs" / (key + ".json"))["source_sha256"]
            if origins.setdefault(frame["preparation"], origin) != origin:
                raise ValueError("Several parent states in one comparison")
            if settings.setdefault(method, frame["settings"]) != frame["settings"]:
                raise ValueError("Method changed within the experiment")
            if (
                method == PBE
                and frame["shell"] <= (2 if profiles else 1)
                and "central_ev_a" not in frame
            ):
                raise ValueError("Missing finite-difference force check")
            rows["interface_forces"].append(frame)
            rows["interface_scans"].extend(scan)
            out[key] = comparison
    result = dict(
        version="contacts-v1",
        complete=not pilot,
        coverage=None if pilot else coverage(pbe_shells),
        source=index["source"],
        input_index=digest(src),
        parents=origins,
        settings={k: json.loads(v) for k, v in settings.items()},
        profile_code=digest(Path("scripts/cluster_profile.py")) if profiles else None,
        results=reports,
        producer=digest(Path(__file__)),
        files={},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "data"
        work.mkdir()
        for name, schema in SCHEMAS.items():
            path = work / (name + ".parquet")
            data = pa.Table.from_pylist(rows[name], schema=schema)
            pq.write_table(data, path, compression="zstd")
            result["files"][name] = dict(
                rows=data.num_rows, sha256=digest(path), bytes=path.stat().st_size
            )
        atomic_json(work / "manifest.json", result)
        if not pilot:
            validate(work)
        work.rename(dest)
    return result


def validate(root):
    report = load(root / "manifest.json")
    matches = report["results"]
    profiles = report.get("profile_code")
    if profiles is not None and profiles != digest(Path("scripts/cluster_profile.py")):
        raise ValueError("Changed profile protocol")
    if (
        report["version"] != "contacts-v1"
        or not report["complete"]
        or report["producer"] != digest(Path(__file__))
        or set(report["files"]) != set(SCHEMAS)
        or set(matches) != set(report["settings"])
        or not CORE.issubset(matches)
        or set(report["parents"]) != {"damped", "opened"}
    ):
        raise ValueError("Partial or changed contact experiment")
    scope = report.get("coverage")
    if not scope or scope != coverage(scope.get("pbe_shells")):
        raise ValueError("Invalid coverage of integer-occupation references")
    panel = requirements(scope["pbe_shells"])
    for m in matches:
        if m not in CORE | {"pbe-def2-svp-2", "pbe-def2-tzvp-1"}:
            raise ValueError("Unknown comparison method")
        expected = set(panel[m]) if m in CORE else {k for k in keyset() if "-2-" in k}
        if set(matches[m]) != expected:
            raise ValueError("Missing contact comparison")
    checked = {}
    geometry = {}
    for name, schema in SCHEMAS.items():
        path = root / (name + ".parquet")
        proof = report["files"][name]
        table = pq.ParquetFile(path)
        if (
            not table.schema_arrow.equals(schema)
            or digest(path) != proof["sha256"]
            or path.stat().st_size != proof["bytes"]
            or table.metadata.num_rows != proof["rows"]
        ):
            raise ValueError("Changed cluster data")
        data = table.read().to_pylist()
        if any(row["split"] != SPLIT for row in data):
            raise ValueError("Wrong split for independent contact test")
        if name == "interface_forces":
            for row in data:
                pair = row["method"], row["fragment"]
                if pair in checked:
                    raise ValueError("Repeated forces")
                ref = matches[pair[0]][pair[1]]
                h, _, _ = row["center"]
                p = np.dot(row["force_ev_a"][h], row["direction"])
                key = row["fragment"]
                identity = [
                    row[field]
                    for field in (
                        "input_sha256",
                        "contact",
                        "preparation",
                        "shell",
                        "center",
                        "source_ids",
                        "atom_numbers",
                        "positions_angstrom",
                        "direction",
                    )
                ]
                if (
                    geometry.setdefault(key, identity) != identity
                    or f"-{row['shell']}-" not in key
                    or not key.endswith("-" + row["preparation"])
                ):
                    raise ValueError("Mismatched fragment geometries")
                if (
                    abs(p - row["projected_ev_a"]) > 1e-8
                    or row["projected_ev_a"] != ref["projected_ev_a"]
                    or ref["sha256"] != row["result_sha256"]
                    or json.loads(row["settings"]) != report["settings"][pair[0]]
                ):
                    raise ValueError("Different fragment force")
                checked[pair] = row
            if len(checked) != sum(len(v) for v in matches.values()):
                raise ValueError("Missing fragment forces")
        else:
            curves = {}
            expected = {(m, k) for m in ("airebo", "xtb") for k in keyset()}
            if profiles:
                expected.update((PBE, k) for k in profile_keys())
            for row in data:
                pair = row["method"], row["fragment"]
                if pair not in expected or row["input_sha256"] != checked[pair]["input_sha256"]:
                    raise ValueError("Unmatched line profile")
                reference_row = checked[pair]
                if (
                    any(row[k] != reference_row[k] for k in ("contact", "preparation", "shell"))
                    or not math.isfinite(row["relative_ev"])
                    or abs(row["energy_ev"] - reference_row["energy_ev"] - row["relative_ev"])
                    > 1e-10
                ):
                    raise ValueError("Unmatched scan or relative energy")
                evidence = matches[pair[0]][pair[1]]["scan"]
                if pair[0] == PBE:
                    at = len(curves.get(pair, ()))
                    if len(evidence["measurements"]) != len(OFFSETS) or at >= len(OFFSETS):
                        raise ValueError("Unexpected number of PBE measurements")
                    proof = evidence["measurements"][at]
                    if any(row[k] != v for k, v in proof.items()):
                        raise ValueError("PBE displacement changed")
                elif row["result_sha256"] != evidence["sha256"]:
                    raise ValueError("Changed displacement provenance")
                h = reference_row["center"][0]
                shifted = np.asarray(reference_row["positions_angstrom"][h]) + row[
                    "offset_angstrom"
                ] * np.asarray(reference_row["direction"])
                if not np.allclose(shifted, row["h_position_angstrom"], atol=1e-10, rtol=0):
                    raise ValueError("Wrong displaced hydrogen position")
                curves.setdefault(pair, []).append(
                    dict(
                        offset_angstrom=row["offset_angstrom"],
                        gap_angstrom=row["h_to_bushing_angstrom"],
                        energy_ev=row["energy_ev"],
                        force_ev_a=row["projected_ev_a"],
                    )
                )
            if set(curves) != expected:
                raise ValueError("Incomplete line profiles")
            for pair, curve in curves.items():
                f = checked[pair]
                check_grid(
                    curve,
                    f["energy_ev"],
                    f["projected_ev_a"],
                    f["h_to_bushing_angstrom"],
                    sparse=pair[0] == PBE,
                )
    return report


def add_release(package, folder):
    data = validate(folder)
    for key, study in (("damped", "search"), ("opened", "opened")):
        src = package.path / "provenance" / f"mobile-{study}.json"
        if not src.is_file():
            raise ValueError("Include both parent mobile studies with the contact comparison")
        parent = load(src)["designs"]["trim_league_uncut"]
        if (
            data["parents"][key] != parent["relaxed_sha256"]
            or data["source"] != parent["pair_sha256"]
        ):
            raise ValueError("Clusters extracted from a different transmission")
    for key, info in data["files"].items():
        package.table(
            key, SPLIT, folder / (key + ".parquet"), rows=info["rows"], sha256=info["sha256"]
        )
    package.add(folder / "manifest.json", "provenance/interface-checks.json")
