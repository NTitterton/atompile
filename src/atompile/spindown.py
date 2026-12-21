"""Flexible spin retention after the static placement test, grouped by shaft."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm import dynamics, geometry, lammps, shaft_drift
from nanollm import spin_transfer as spin
from nanollm.posttrain import arena

from .fetch import atomic_json, digest

TABLE = "bearing_retention"
V = pa.list_(pa.float64())
MAT = pa.list_(V)
SCHEMA = pa.schema(
    dict(
        split=pa.string(),
        id=pa.string(),
        shaft=pa.string(),
        bearing=pa.string(),
        policies=pa.list_(pa.string()),
        seed=pa.int32(),
        load_nn=pa.float64(),
        temperature_k=pa.int32(),
        minimization_steps=pa.int32(),
        end_force_norm_ev_a=pa.float64(),
        warm_end_temperature_k=pa.float64(),
        time_ps=V,
        total_energy_ev=V,
        shaft_center_angstrom=MAT,
        lz_amu_a2_per_ps=V,
        izz_amu_a2=V,
        final_xyz_angstrom=MAT,
        **dict.fromkeys(spin.MEASURES, pa.float64()),
        result_sha256=pa.string(),
        input_sha256=pa.string(),
    )
)


def rows(plan, results, *, followup=False):
    ids = {q["request"]["shaft"]: q["id"] for q in plan["requests"]}
    for (label, seed), names in spin.cases(plan).items():
        shaft = geometry.Bearing.parse(label).shaft.key
        data = results[label, seed]
        trace = dict(data["trace"])
        if trace.pop("id") != label:
            raise ValueError("Wrong installed sleeve")
        yield dict(
            split="diagnostic" if followup else "test",
            id=ids[shaft],
            shaft=shaft,
            bearing=label,
            policies=names,
            **trace,
            effective_turns=data["metrics"]["effective_turns"],
            result_sha256=data["sha256"],
            input_sha256=data["input_sha256"],
        )


def validate(folder, *, followup=False):
    files = spin.read(folder / "manifest.json")
    if set(files) != {"plan.json", "report.json", "runs.parquet"} or any(
        digest(folder / k) != v for k, v in files.items()
    ):
        raise ValueError("Changed bearing study")
    plan = spin.read(folder / "plan.json")
    report = spin.read(folder / "report.json")
    cfg = plan["settings"]
    if report["plan"] != files["plan.json"]:
        raise ValueError("Different spin plan")
    if followup:
        if plan != shaft_drift.prepare():
            raise ValueError("Changed bearing crossover")
    else:
        spin.validate_settings(cfg)
        if (
            plan["potential"] != lammps.POTENTIAL_SHA256
            or set(q["request"]["shaft"] for q in plan["requests"]) != set(spin.TEST)
            or len(plan["requests"]) != len(spin.TEST)
            or plan["source"]
            != {m.__name__: digest(Path(m.__file__)) for m in (lammps, geometry, dynamics, arena)}
        ):
            raise ValueError("Changed spin geometry or simulator")
    table = pq.ParquetFile(folder / "runs.parquet")
    if not table.schema_arrow.equals(SCHEMA):
        raise ValueError("Wrong spin schema")
    mapped = spin.cases(plan)
    lookup = {q["request"]["shaft"]: q["id"] for q in plan["requests"]}
    checked = {}
    for row in table.read().to_pylist():
        b = geometry.Bearing.parse(row["bearing"])
        seed = row["seed"]
        case = b.key, seed
        if (
            case in checked
            or row["policies"] != mapped.get(case)
            or row["input_sha256"] != spin.script_id(b, cfg, seed)
            or row["split"] != ("diagnostic" if followup else "test")
            or row["id"] != lookup[b.shaft.key]
            or row["shaft"] != b.shaft.key
        ):
            raise ValueError("Different spin case")
        stats = spin.metrics(dict(row, id=b.key), b, cfg, seed)
        if stats["effective_turns"] != row["effective_turns"]:
            raise ValueError("Rotation integral mismatch")
        checked[case] = dict(
            binary=report["binary" if followup else "build"],
            trace=row,
            plan=files["plan.json"],
            input_sha256=row["input_sha256"],
            metrics=stats,
            sha256=row["result_sha256"],
        )
    summarize = shaft_drift.summarize if followup else spin.summarize
    if summarize(plan, checked) != report:
        raise ValueError("Spin report mismatch")
    return files, table.metadata.num_rows


def build(dest, plan, results, report, *, followup=False):
    if dest.exists():
        raise FileExistsError("Use a new directory for the spin study")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "records"
        atomic_json(folder / "plan.json", plan)
        atomic_json(folder / "report.json", report)
        pq.write_table(
            pa.Table.from_pylist(list(rows(plan, results, followup=followup)), schema=SCHEMA),
            folder / "runs.parquet",
            compression="zstd",
        )
        atomic_json(folder / "manifest.json", {p.name: digest(p) for p in sorted(folder.iterdir())})
        validate(folder, followup=followup)
        folder.rename(dest)


def add_release(pkg, folder, *, followup=False):
    files, n = validate(folder, followup=followup)
    plan = spin.read(folder / "plan.json")
    prefix, name, split = (
        ("drift", "bearing_drift", "diagnostic") if followup else ("spindown", TABLE, "test")
    )
    if followup:
        if (
            pkg.files.get("provenance/spindown/report.json", {}).get("sha256")
            != plan["settings"]["parent_sha256"]
        ):
            raise ValueError("Include the matching parent bearing study")
    elif plan["questions"] != pkg.files["data/design/test/bearing.parquet"]["sha256"]:
        raise ValueError("Include the matching held-out bearing prompts")
    pkg.table(name, split, folder / "runs.parquet", rows=n, sha256=files["runs.parquet"])
    pkg.add(folder / "manifest.json", f"provenance/{prefix}/manifest.json")
    for name in ("plan.json", "report.json"):
        pkg.add(folder / name, f"provenance/{prefix}/" + name, sha256=files[name])
