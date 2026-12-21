"""Build a standalone, training-only dataset of linked motions and request-level grades."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from robust_results import ARMS, PHASES, delivery, reasons

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.release import Package

CARD = Path(__file__).resolve().parents[1] / "cards/robust-cycles.md"
TXT = pa.string()
FLOAT = pa.float64()
INT = pa.int32()
BOOL = pa.bool_()

SCHEMA = {
    "requests": pa.schema(
        dict(
            id=TXT,
            prompt=TXT,
            details=TXT,
            mesh=TXT,
            goal=TXT,
            support_nn=FLOAT,
            nominal_target=TXT,
            robust_target=TXT,
            nominal_short_passes=INT,
            robust_short_passes=INT,
            strict_contrast=BOOL,
            same_code=BOOL,
            nominal_primary=FLOAT,
            robust_primary=FLOAT,
            nominal_refined=FLOAT,
            robust_refined=FLOAT,
        )
    ),
    "motions": pa.schema(
        dict(
            token=TXT,
            mesh=TXT,
            span_angstrom=FLOAT,
            axial_angstrom=FLOAT,
            clock=INT,
            load_pn_nm=FLOAT,
            pitch_ps=FLOAT,
            dt_ps=FLOAT,
            cold_start=BOOL,
            sigma_multiplier=FLOAT,
            requested_pitches=INT,
            status=TXT,
            steps=INT,
            reason=TXT,
            initial_phase_teeth=FLOAT,
            elapsed_ps=FLOAT,
            ratio_fraction=FLOAT,
            peak_phase_teeth=FLOAT,
            phase_std_teeth=FLOAT,
            min_r_over_sigma=FLOAT,
            peak_reaction_nn=FLOAT,
            peak_motor_torque_pn_nm=FLOAT,
            rms_motor_torque_pn_nm=FLOAT,
            positive_work_ev=FLOAT,
            net_work_ev=FLOAT,
            load_work_ev=FLOAT,
            delta_energy_ev=FLOAT,
            energy_error_ev=FLOAT,
            energy_error_fraction=FLOAT,
            delivery_fraction=FLOAT,
        )
    ),
    "grades": pa.schema(
        dict(
            id=TXT,
            teacher=TXT,
            code=TXT,
            phase=TXT,
            condition=TXT,
            token=TXT,
            admissible=BOOL,
            accurate=BOOL,
            utility=FLOAT,
            delivery=FLOAT,
            failed=pa.list_(TXT),
        )
    ),
}


def request(i, row, ref, cases):
    entry = dict(
        id=i,
        prompt=ref["prompt"],
        details=ref["details"],
        mesh=row["brief"].mesh,
        goal=row["brief"].goal,
        support_nn=float(row["brief"].support),
        **row["actions"],
        strict_contrast=row["strict"],
        same_code=row["same"],
    )
    for arm in ARMS:
        name = arm.removesuffix("_target")
        entry[name + "_short_passes"] = row["passes"][arm]
        for phase in PHASES[1:]:
            entry[name + "_" + phase] = sum(
                delivery(row["trials"][arm, phase, c]) for c in cases
            ) / len(cases)
    return entry


def motion(k, r):
    setup = dict(
        mesh=k.mesh,
        span_angstrom=k.span,
        axial_angstrom=k.axial,
        clock=k.clock,
        load_pn_nm=k.load,
        pitch_ps=k.pitch,
        dt_ps=k.dt,
        cold_start=k.cold,
        sigma_multiplier=k.scale,
        requested_pitches=k.pitches,
    )
    if r["status"] == "unseated":
        if r.keys() != {"status", "steps", "reason"}:
            raise ValueError("Unseated rotor with measured fields")
    elif any(r.get(j) != v for j, v in setup.items()) or r.keys() != set(
        SCHEMA["motions"].names
    ) - {"reason", "token"}:
        raise ValueError("Recorded motion has the wrong fields or conditions")
    return dict(token=k.token, **(setup | r))


def grades(i, row):
    for (arm, phase, case), trial in row["trials"].items():
        yield dict(
            id=i,
            teacher=arm,
            code=row["actions"][arm],
            phase=phase,
            condition=case,
            token=trial["token"],
            admissible=trial["admissible"],
            accurate=trial["accurate"],
            utility=trial["utility"],
            delivery=delivery(trial),
            failed=reasons(trial, row["brief"].support),
        )


def write(p, table, items):
    data = pa.Table.from_pylist(items, schema=SCHEMA[table])
    if data.num_rows != len(items) or not data.num_rows:
        raise ValueError("Missing output records")
    pq.write_table(data, p, compression="zstd", compression_level=6, row_group_size=2048)
    with pq.ParquetFile(p) as file:
        if not file.read(use_threads=False).equals(data):
            raise ValueError("Parquet did not round trip")


def publish(panel, refs, source, dest, result):
    out = dest.resolve()
    if dest.exists() or dest.is_symlink() or source.sha256 != panel.cfg["source"]:
        raise ValueError("Choose a new target and the pinned label source")
    content = dict(
        requests=[request(i, row, refs[i], panel.cfg["cases"]) for i, row in panel.rows.items()],
        motions=[motion(k, panel.trials[k]) for k in sorted(panel.trials, key=lambda v: v.token)],
        grades=[entry for i, row in panel.rows.items() for entry in grades(i, row)],
    )
    if (
        {x["token"] for x in content["grades"]} != {x["token"] for x in content["motions"]}
        or len(content["motions"]) != sum(panel.plan["counts"].values())
        or len(content["grades"])
        != len(content["requests"]) * len(ARMS) * (1 + 2 * len(panel.cfg["cases"]))
    ):
        raise ValueError("Incomplete grade coverage")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        scratch = Path(temp)
        package = Package(scratch / "release", link_large=False)
        for name, items in content.items():
            path = scratch / (name + ".parquet")
            write(path, name, items)
            package.table(name, "train", path, rows=len(items))
        for file in ("Diamond_Machine_Parts.LICENSE", "catalog.json", "objects.csv", "labels.json"):
            key = "provenance/" + file
            package.add(
                referenced(source.root, source.files, key), key, sha256=source.files[key]["sha256"]
            )
        for file, record in (("protocol.json", panel.cfg), ("results.json", result)):
            atomic_json(scratch / file, record)
            package.add(scratch / file, "provenance/" + file)
        package.finish(
            CARD,
            "AtomPile Drive Cycles",
            "requests",
            dict(LABELS=source.sha256, MACHINES=panel.cfg["machines"], BUILD=panel.plan["context"]),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        package.path.rename(out)
    return dict(
        sha256=digest(out / "manifest.json"),
        bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
        files=sum(f.is_file() for f in out.rglob("*")),
        rows={name: len(rows) for name, rows in content.items()},
    )
