"""Verify large constant-torque drives against atom graphs, the speed controls and recorded forces."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nanollm.gears import dynamics, tournament
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.transmission import coupled, radial
from nanollm.transmission import large_motor as study

from . import coupled as audit
from . import long_drive
from .fetch import atomic_json, digest
from .torque import close

ROOT = Path("artifacts/atompile/large-motor")
PARTS = Path("artifacts/atompile/large")
REPORT = Path("reports/large-motor.json")
TABLE = "large_motor"
FILE = TABLE + ".parquet"
read = study.read
INT, REAL, TEXT = pa.int32(), pa.float64(), pa.string()
point = pa.struct(dict(step=INT, **dict.fromkeys(coupled.COLUMNS, REAL)))
KEYS = (
    "design",
    "mode",
    "setup",
    "driver_edit",
    "follower_edit",
    "start",
    "clock",
    "span_angstrom",
    "axial_angstrom",
    "sigma_multiplier",
    "dt_ps",
    "pitch_ps",
    "load_pn_nm",
    "support_nn",
    "target_turns",
)
SCHEMA = pa.schema(
    dict(
        **{k: long_drive.SCHEMA.field(k).type for k in KEYS},
        prescribed_sha256=TEXT,
        prescribed_passed=pa.bool_(),
        prescribed_delivery=REAL,
        condition=TEXT,
        applied_torque_pn_nm=REAL,
        pitches=INT,
        ideal_work_ev=REAL,
        requested_steps=INT,
        **dict.fromkeys((*audit.CONFIG, *audit.RESULTS), REAL),
        steps=INT,
        status=TEXT,
        reason=TEXT,
        admissible=pa.bool_(),
        failures=pa.list_(TEXT),
        credit=REAL,
        samples=pa.list_(point),
        sha256=TEXT,
    )
)


def dimensions(parts):
    """Recover mass and polar moments directly from the four archived rotor graphs."""
    records = {}
    for r in pq.ParquetFile(parts / "large_parts.parquet").read().to_pylist():
        atoms = np.array(r["atomic_numbers"])
        xyz = np.array(r["positions_angstrom"])
        masses = np.where(atoms == 6, 12.011, 1.008)
        inertia = float((masses * (xyz[:, :2] ** 2).sum(1)).sum())
        close(inertia, r["inertia_amu_a2"])
        index = (r["rotor"], r["edit"])
        if index in records:
            raise ValueError("Repeated large rotor")
        records[index] = dict(
            inertia=inertia * dynamics.INERTIA_CONVERSION,
            mass=float(masses.sum()) * dynamics.INERTIA_CONVERSION,
            offset=float(np.linalg.norm(np.average(xyz[:, :2], weights=masses, axis=0))),
        )
    if set(records) != {("S16", 0), ("S16", 60), ("S32", 0), ("S32", 57)}:
        raise ValueError("Missing S16 or S32 rotor")
    return records


def paired(settings, control):
    """Read the identical installation from the independent prescribed-motion panel."""
    if (
        digest(control / "recipe.json") != settings["parent"]
        or settings["parent"] != read(study.PARENT)["recipe"]
    ):
        raise ValueError("Unmatched prescribed-speed control")
    spec = read(control / "recipe.json")
    if any(
        settings["machine"][k] != spec[k]
        for k in ("plan", "setups", "programs", "reference", "parent")
    ):
        raise ValueError("Different installation errors or geometry")
    path = control / "long_drive.parquet"
    proof = read(control / "manifest.json")
    if digest(path) != proof["table"]["sha256"] or proof["report"] != read(study.PARENT):
        raise ValueError("Changed three-turn study")
    common = {}
    for r in pq.ParquetFile(path).read(columns=[*KEYS, "sha256", "passed", "whole"]).to_pylist():
        key = (r["mode"], r["setup"], r["design"])
        if key in common:
            raise ValueError("Multiple speed controls")
        common[key] = dict(
            **{k: r[k] for k in KEYS},
            prescribed_sha256=r["sha256"],
            prescribed_passed=r["passed"],
            prescribed_delivery=(r["whole"] or {}).get("delivery_fraction"),
        )
    if set(common) != set(study.original.tasks(spec)):
        raise ValueError("Missing speed controls")
    return common


def record(settings, key, control, entry):
    result = entry["result"]
    data = result["data"]
    point = study.request(settings, key)
    params = asdict(point)
    params["loads"] = list(point.loads)
    if (
        entry["key"] != list(key)
        or entry["sha256"] != tournament.fingerprint(result)
        or data["version"] != "torque-and-support-v1"
        or data["gain"] != 1.0
        or data["request"] != params
        or any(data[k] != control[k] for k in ("dt_ps", "span_angstrom", "axial_angstrom", "clock"))
    ):
        raise ValueError("Unmatched large motor program")
    study.verify(settings, key, result)
    row = dict(
        **control,
        condition="rest" if data["cold"] else "warm",
        applied_torque_pn_nm=data["torque_pn_nm"],
        **{
            k: data.get(k)
            for k in (
                *audit.CONFIG,
                *audit.RESULTS,
                "pitches",
                "ideal_work_ev",
                "requested_steps",
                "steps",
                "status",
                "reason",
                "admissible",
                "failures",
                "credit",
            )
        },
        samples=[
            dict(step=i, **dict(zip(coupled.COLUMNS, point, strict=True)))
            for i, point in zip(result["indices"], result["trace"], strict=True)
        ],
    )
    row["sha256"] = tournament.fingerprint(row)
    return row


def trajectory(r):
    """Recheck the elapsed time grid, both peak reactions, early exits and energy endpoints."""
    rows = r["samples"]
    if r["status"] == "unseated":
        if rows:
            raise ValueError("Unseated pair has samples")
        return []
    idx = [s["step"] for s in rows]
    steps = r["steps"]
    stride = round(r["pitch_ps"] / (10 * r["dt_ps"]))
    required = {*range(0, steps + 1, stride), steps, steps // 2}
    points = np.array([[v[k] for k in coupled.COLUMNS] for v in rows])
    if (
        idx != sorted(set(idx))
        or not required.issubset(idx)
        or idx[-1] != steps
        or len(idx) > len(required) + 7
        or not np.isfinite(points).all()
    ):
        raise ValueError("Changed coarse or peak samples")
    t, a, b, wa, wb, work, e, fx, fy, fz, _, _, gap, phase, x, v, heat = points.T
    if (
        not np.allclose(t, r["dt_ps"] * np.array(idx), atol=1e-10, rtol=0)
        or np.any(np.diff(work) < 0)
        or np.any(np.diff(heat) < 0)
        or any(z[0] for z in (a, work, x, v, heat))
    ):
        raise ValueError("Invalid boundary or work records")
    speed = r["target_driver_rad_ps"] if r["condition"] == "warm" else 0
    close(wa[0], speed)
    close(wb[0], -0.5 * speed)
    close(b[0], math.pi + math.tau / 32 * (r["clock"] + 0.5 + r["initial_phase_teeth"]))
    close(phase[0], r["initial_phase_teeth"])
    expected = (a * 16 + (b - b[0]) * 32) / math.tau + r["initial_phase_teeth"]
    if not np.allclose(phase, expected, atol=1e-10, rtol=0):
        raise ValueError("Phase not relative to actual input angle")
    side = x * r["spring_ev_a2"] + v * r["damping_ev_ps_a2"]
    magnitude = fy**2 + fz**2
    for name, value in dict(
        driver_turns=a[-1] / math.tau,
        follower_turns=(b[-1] - b[0]) / math.tau,
        halfway_follower_turns=(b[idx.index(steps // 2)] - b[0]) / math.tau,
        delta_contact_ev=e[-1] - e[0],
        final_velocity_angstrom_ps=v[-1],
        min_travel_angstrom=min(x),
        max_travel_angstrom=max(x),
        final_travel_angstrom=x[-1],
        final_driver_rad_ps=wa[-1],
        final_follower_rad_ps=wb[-1],
        load_work_ev=work[-1],
        mount_heat_ev=heat[-1],
        peak_speed_ratio=np.abs(wa / r["target_driver_rad_ps"]).max(),
        min_r_over_sigma=gap.min(),
        peak_phase_teeth=np.abs(phase).max(),
        peak_driver_nn=math.sqrt(np.max(fx**2 + magnitude)) * EV_PER_ANGSTROM_TO_NN,
        peak_follower_nn=math.sqrt(np.max(side**2 + magnitude)) * EV_PER_ANGSTROM_TO_NN,
    ).items():
        close(r[name], value)
    ends = [i * stride * 320 for i in range(4) if i * stride * 320 <= steps]
    output = math.copysign(1, -r["load_pn_nm"])
    segments = []
    for first, last in zip(ends[:-1], ends[1:], strict=True):
        i, j = idx.index(first), idx.index(last)
        segments.append(
            dict(
                output_turns=float(output * (b[j] - b[i]) / math.tau),
                load_ev=float(work[j] - work[i]),
                heat_ev=float(heat[j] - heat[i]),
            )
        )
    return segments


def check_row(row, settings, key, ref, parts):
    if (
        row["sha256"] != tournament.fingerprint({k: v for k, v in row.items() if k != "sha256"})
        or any(row[k] != v for k, v in ref.items())
        or row["condition"] != ("rest" if row["mode"] == "cold" else "warm")
        or row["pitches"] != 96
        or row["pitch_ps"] != 150
        or row["requested_steps"] != round(14400 / row["dt_ps"])
        or not 0 <= row["steps"] <= row["requested_steps"]
        or row["applied_torque_pn_nm"] != 0.5 * row["load_pn_nm"]
        or row["stiffness_n_m"] != settings["plan"]["stiffness_n_m"]
        or row["damping_ratio"] != settings["plan"]["damping_ratio"]
        or key != (row["mode"], row["setup"], row["design"])
    ):
        raise ValueError("Changed powered row or role")
    d = parts["S16", row["driver_edit"]]
    f = parts["S32", row["follower_edit"]]
    close(row["driver_inertia_ev_ps2"], d["inertia"])
    close(row["follower_inertia_ev_ps2"], f["inertia"])
    close(row["centroid_offset_angstrom"], f["offset"])
    close(row["mass_ev_ps2_a2"], f["mass"])
    close(row["stroke_angstrom"], radial.STROKE)
    close(row["spring_ev_a2"], row["stiffness_n_m"] / radial.TO_NEWTON_PER_METER)
    close(
        row["damping_ev_ps_a2"],
        2 * row["damping_ratio"] * math.sqrt(f["mass"] * row["spring_ev_a2"]),
    )
    close(row["ideal_work_ev"], abs(row["load_pn_nm"]) * 3 * math.tau / EV_TO_PN_NM)
    audit.verify(dict(row, clamped=False), teeth=(16, 32))
    return trajectory(row)


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def describe(rows, segments):
    complete = [r for r in rows if r["status"] == "completed"]
    good = [r for r in rows if r["admissible"]]
    shared = [r for r in good if r["prescribed_passed"]]
    outcome = Counter(f for r in rows for f in r["failures"])
    return dict(
        trials=len(rows),
        completed=len(complete),
        passes=len(good),
        failures=dict(sorted(outcome.items())),
        mean_credit=mean(r["credit"] for r in rows),
        delivery_zero=mean(r["delivery_fraction"] if r["admissible"] else 0.0 for r in rows),
        mean_success_delivery=mean(r["delivery_fraction"] for r in good),
        mean_success_work_ev=mean(r["load_work_ev"] for r in good),
        mean_success_support_nn=mean(r["peak_reaction_nn"] for r in good),
        mean_success_heat_ev=mean(r["mount_heat_ev"] for r in good),
        actual_turns=mean(
            math.copysign(1, -r["load_pn_nm"]) * (r["follower_turns"] or 0.0) for r in rows
        ),
        completed_late_speed=mean(r["late_throughput"] for r in complete),
        completed_stalled=sum(abs(r["late_throughput"]) < 0.1 for r in complete),
        completed_windows=[
            {
                field: mean(w[j][field] for w in segments if len(w) == 3)
                for field in ("output_turns", "load_ev", "heat_ev")
            }
            for j in range(3)
        ],
        prescribed_passes=sum(r["prescribed_passed"] for r in rows),
        shared=len(shared),
        prescribed_only=sum(r["prescribed_passed"] for r in rows) - len(shared),
        motor_only=len(good) - len(shared),
        shared_delivery=[
            mean(r[field] for r in shared) for field in ("delivery_fraction", "prescribed_delivery")
        ],
    )


def draws(plan, rows):
    strata = [
        [i for i, r in enumerate(rows) if r["load_pn_nm"] == w] for w in (-1080, -720, 720, 1080)
    ]
    if any(len(k) != 16 for k in strata):
        raise ValueError("Expected 16 installations at each signed load")
    random = np.random.default_rng(plan["seed"])
    return np.hstack([random.choice(k, (plan["draws"], len(k))) for k in strata])


def contrast(left, right, sample):
    if any(
        (a["setup"], a["load_pn_nm"]) != (b["setup"], b["load_pn_nm"])
        for a, b in zip(left, right, strict=True)
    ):
        raise ValueError("Pair on the exact installation")

    def interval(fn):
        d = np.array([fn(a) * 1.0 - fn(b) for a, b in zip(left, right, strict=True)])
        delta = d[sample].mean(1)
        return dict(
            difference=mean(d),
            interval=np.quantile(delta, [0.025, 0.975]).tolist(),
            wins=int((d > 1e-12).sum()),
            losses=int((d < -1e-12).sum()),
            ties=int((np.abs(d) <= 1e-12).sum()),
        )

    common = [
        (a, b) for a, b in zip(left, right, strict=True) if a["admissible"] and b["admissible"]
    ]
    shared = dict(count=len(common))
    for field in (
        "delivery_fraction",
        "load_work_ev",
        "late_throughput",
        "peak_reaction_nn",
        "mount_heat_ev",
    ):
        shared[field] = [mean(pair[i][field] for pair in common) for i in (0, 1)]
    return dict(
        credit=interval(lambda r: r["credit"]),
        pass_rate=interval(lambda r: r["admissible"]),
        delivery_zero=interval(lambda r: r["delivery_fraction"] if r["admissible"] else 0.0),
        common=shared,
    )


def summarize(settings, sha, rows, windows):
    plan = settings["plan"]

    def group(mode, arm):
        return [
            key
            for key in study.original.tasks(settings["machine"])
            if key[0] == mode and key[2] == arm
        ]

    def describe_keys(keys):
        return describe([rows[k] for k in keys], [windows[k] for k in keys])

    by_mode = {
        tag: {name: describe_keys(group(tag, name)) for name in plan["arms"]}
        for tag in study.original.MODES
    }
    by_load = {}
    for load in settings["machine"]["plan"]["loads"]:
        by_load[str(load)] = {
            name: describe_keys([k for k in group("warm", name) if rows[k]["load_pn_nm"] == load])
            for name in plan["arms"]
        }
    warm = {name: [rows[k] for k in group("warm", name)] for name in plan["arms"]}
    sample = draws(plan, warm["compact_both"])
    paired = {a + "_vs_" + b: contrast(warm[a], warm[b], sample) for a, b in plan["contrasts"]}
    repeat = {}
    for tag in ("half", "cold"):
        repeat[tag] = {}
        for arm in plan["arms"]:
            subset = group(tag, arm)
            matches = [(rows["warm", i, k], rows[tag, i, k]) for _, i, k in subset]
            repeat[tag][arm] = dict(
                lost=[a["setup"] for a, b in matches if a["admissible"] and not b["admissible"]],
                gained=[b["setup"] for a, b in matches if b["admissible"] and not a["admissible"]],
                both=sum(a["admissible"] and b["admissible"] for a, b in matches),
                warm_credit=mean(a["credit"] for a, b in matches),
                repeated_credit=mean(b["credit"] for a, b in matches),
                mean_absolute_change=mean(abs(a["credit"] - b["credit"]) for a, b in matches),
            )
    return dict(
        version=plan["version"],
        recipe=sha,
        paired_speed_recipe=settings["parent"],
        rows=len(rows),
        steps=sum(r["steps"] for r in rows.values()),
        samples=sum(r["sample_count"] for r in rows.values()),
        primary=paired["compact_both_vs_wide_stock"]["credit"],
        by_mode=by_mode,
        by_load=by_load,
        paired=paired,
        checks=repeat,
        intervals=dict(
            draws=plan["draws"],
            seed=plan["seed"],
            unit="installation",
            strata="signed load",
            percentiles=[2.5, 97.5],
        ),
    )


def check(folder, *, parts=PARTS, control=long_drive.ROOT, portable=False, create=False):
    inventory = read(folder / "recipe.json")
    sha = digest(folder / "recipe.json")
    path = folder / FILE
    native = study.specification()
    if portable:
        for k in ("_contact.so", "_trajectory.so"):
            native["machine"]["experiment"]["source"][k] = inventory["machine"]["experiment"][
                "source"
            ][k]
        key = "nanollm/transmission/_coupled.so"
        native["sources"][key] = inventory["sources"][key]
    table = pq.ParquetFile(path)
    if native != inventory or table.schema_arrow != SCHEMA or table.metadata.num_rows != 384:
        raise ValueError("Unexpected machine variant or measurement schema")
    stats = dimensions(parts)
    speed = paired(inventory, control)
    ordered = {}
    boundaries = {}
    records = (r for batch in table.iter_batches(batch_size=8) for r in batch.to_pylist())
    for key, r in zip(study.original.tasks(inventory["machine"]), records, strict=True):
        boundaries[key] = check_row(r, inventory, key, speed[key], stats)
        ordered[key] = {k: v for k, v in r.items() if k != "samples"}
        ordered[key]["sample_count"] = len(r["samples"])
    stats = summarize(inventory, sha, ordered, boundaries)
    receipt = dict(
        recipe=sha,
        writer=digest(Path(__file__)),
        table=dict(rows=384, sha256=digest(path)),
        report=stats,
        large_parts=digest(parts / "large_parts.parquet"),
        prescribed=digest(control / "long_drive.parquet"),
    )
    if create:
        atomic_json(folder / "manifest.json", receipt)
    if read(folder / "manifest.json") != receipt:
        raise ValueError("Changed large motor archive or report")
    return receipt


def build(root=study.ROOT, dest=ROOT):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    study.collect(root, verify_only=True)
    settings = read(root / "recipe.json")
    source = digest(root / "recipe.json")
    speed = paired(settings, long_drive.ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".large-motor-") as tmp:
        folder = Path(tmp) / "study"
        folder.mkdir()
        shutil.copyfile(root / "recipe.json", folder / "recipe.json")
        with pq.ParquetWriter(folder / FILE, SCHEMA, compression="zstd") as writer:
            rows = []
            for key in study.original.tasks(settings["machine"]):
                mode, i, name = key
                entry = read(root / "trials" / f"{mode}-{i:02}-{name}.json")
                if entry["recipe"] != source:
                    raise ValueError("Different source recipe")
                rows.append(record(settings, key, speed[key], entry))
                if len(rows) == 8:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    rows.clear()
            if rows:
                raise ValueError("Expected exactly 48 groups")
        receipt = check(folder, create=True)
        folder.rename(dest)
    return receipt["report"]


def add_release(package, folder, parts, control):
    info = check(folder, parts=parts, control=control)
    package.table(TABLE, "diagnostic", folder / FILE, **info["table"])
    for name in ("recipe.json", "manifest.json"):
        package.add(folder / name, "provenance/large-motor/" + name)
