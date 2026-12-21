"""Export every distinct full-cycle test trajectory, linked to its deployment request."""

from __future__ import annotations

import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import moving, transfer
from nanollm.posttrain.moving_arena import MovingBrief

from .fetch import atomic_json, digest

TABLE = "gear_cycles"
SCHEMA = pa.schema(
    dict(
        split=pa.string(),
        id=pa.string(),
        case=pa.string(),
        action=pa.string(),
        policies=pa.list_(pa.string()),
        mesh=pa.string(),
        goal=pa.string(),
        support_nn=pa.int16(),
        clock=pa.int16(),
        span_angstrom=pa.float64(),
        axial_angstrom=pa.float64(),
        pitch_ps=pa.float64(),
        load_pn_nm=pa.float64(),
        dt_ps=pa.float64(),
        requested_pitches=pa.int16(),
        cold_start=pa.bool_(),
        sigma_multiplier=pa.float64(),
        status=pa.string(),
        reason=pa.string(),
        steps=pa.int32(),
        admissible=pa.bool_(),
        accurate=pa.bool_(),
        utility=pa.float64(),
        **dict.fromkeys(moving.METRICS, pa.float64()),
    )
)


def rows(plan, data):
    for i, question in enumerate(plan["requests"]):
        b = MovingBrief(**question["brief"])
        groups = {}
        for policy, rec in question["selected"].items():
            groups.setdefault(rec["move"], []).append(policy)
        mesh = transfer.grid_for(b.mesh).mesh
        pitches = math.lcm(mesh.driver.teeth, mesh.follower.teeth)
        for move, names in groups.items():
            pose = b.physical(move)
            cases = data[i, move]
            for key, trial, step in transfer.conditions(plan["config"], b, question["slot"]):
                entry = cases[key]
                # Even a failed initialization has a physical configuration and duty.
                yield dict(
                    split="test",
                    id=question["id"],
                    case=key,
                    action=move,
                    policies=names,
                    mesh=b.mesh,
                    goal=b.goal,
                    support_nn=b.support,
                    clock=pose["clock"],
                    span_angstrom=pose["span_angstrom"] + trial.get("span_delta", 0),
                    axial_angstrom=pose["axial_angstrom"] + trial.get("axial_delta", 0),
                    pitch_ps=trial.get("pitch_ps", b.pitch),
                    load_pn_nm=trial.get("load_pn_nm", b.load),
                    requested_pitches=pitches,
                    dt_ps=entry.get("dt_ps", step),
                    cold_start=trial.get("cold", False),
                    sigma_multiplier=trial.get("scale", 1),
                    **{
                        k: entry.get(k)
                        for k in (
                            "status",
                            "reason",
                            "steps",
                            "admissible",
                            "accurate",
                            "utility",
                            *moving.METRICS,
                        )
                    },
                )


def check(table, plan, report):
    if (
        not table.schema.equals(SCHEMA)
        or table.num_rows != report["simulations"]
        or sum(table["steps"].to_pylist()) != report["steps"]
        or plan["config"] != report["config"]
    ):
        raise ValueError("Incorrect cycle table or request configuration")
    records = table.to_pylist()
    expected = Counter()
    accepted = Counter()
    for question in plan["requests"]:
        for name, action in question["selected"].items():
            for key, _, _ in transfer.conditions(
                plan["config"], MovingBrief(**question["brief"]), question["slot"]
            ):
                expected[question["id"], name, action["move"], key] += 1
    actual = Counter()
    seen = set()
    for row in records:
        key = row["id"], row["action"], row["case"]
        if (
            row["split"] != "test"
            or not row["policies"]
            or key in seen
            or row["admissible"]
            and (
                row["status"] != "completed"
                or not row["accurate"]
                or row["delivery_fraction"] is None
            )
        ):
            raise ValueError("Repeated or invalid cycle measurement")
        seen.add(key)
        for name in row["policies"]:
            actual[row["id"], name, row["action"], row["case"]] += 1
            if row["case"] != "half_step" and row["admissible"]:
                accepted[name] += 1
    if actual != expected or any(
        accepted[name] != v["overall"]["passed"] for name, v in report["policies"].items()
    ):
        raise ValueError("Different model decisions or motion outcomes")


def build(dest, plan, data, report):
    if dest.exists():
        raise FileExistsError("Choose a new full-cycle table directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(list(rows(plan, data)), schema=SCHEMA)
    check(table, plan, report)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "staged"
        atomic_json(folder / "plan.json", plan)
        atomic_json(folder / "report.json", report)
        if digest(folder / "plan.json") != report["recipe"]:
            raise ValueError("Changed full-cycle selection")
        pq.write_table(table, folder / "cycles.parquet", compression="zstd")
        atomic_json(
            folder / "manifest.json", {file.name: digest(file) for file in sorted(folder.iterdir())}
        )
        folder.rename(dest)


def add_release(pkg, folder):
    src = folder / "manifest.json"
    files = json.loads(src.read_bytes())
    if set(files) != {"cycles.parquet", "report.json", "plan.json"}:
        raise ValueError("Incomplete cycle study")
    plan = transfer.read(folder / "plan.json")
    report = transfer.read(folder / "report.json")
    if plan["config"]["version"] != transfer.VERSION:
        raise ValueError("Different cycle protocol")
    if (
        plan["cad"] != pkg.files["data/cad/reference/reference.parquet"]["sha256"]
        or plan["briefs"] != pkg.files["data/design/test/drive.parquet"]["sha256"]
        or plan["code"] != transfer.source_hashes()
        or report["recipe"] != files["plan.json"]
    ):
        raise ValueError("Cycles require the original test briefs, simulation and CAD")
    check(pq.ParquetFile(folder / "cycles.parquet").read(), plan, report)
    pkg.add(src, "provenance/cycles/manifest.json")
    for name in ("plan.json", "report.json"):
        pkg.add(folder / name, "provenance/cycles/" + name, sha256=files[name])
    pkg.table(
        TABLE,
        "test",
        folder / "cycles.parquet",
        rows=report["simulations"],
        sha256=files["cycles.parquet"],
    )
