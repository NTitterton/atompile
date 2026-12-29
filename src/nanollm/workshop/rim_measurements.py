"""Encode complete gear launches, relaxed states and full stationary torque probes."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from atompile import gear_states
from atompile import rim_results as result

from . import rim_drawings as design
from . import small_rim_drive as size
from . import tooth_motion as mixed
from .body_archive import BOOL, FLOAT, INT, LONG, TEXT, encoded

d, base, scan = design.d, design.base, design.scan
f = d.f
TRIALS = pa.schema(
    dict(body=TEXT, offset=INT, planned=INT, saved=INT, failure=TEXT, verdict=TEXT, prior=BOOL)
)
EQUILIBRIA = pa.schema(
    dict(
        body=TEXT,
        per_pitch=INT,
        index=INT,
        load_pN_nm=INT,
        reason=TEXT,
        lag=FLOAT,
        input_pN_nm=FLOAT,
        ticks=LONG,
        gap=FLOAT,
        support_nN=FLOAT,
        imbalance_pN_nm=FLOAT,
    )
)
LAUNCHES = pa.schema(
    [*base.DYNAMIC, pa.field("opening", INT), pa.field("mount", TEXT), pa.field("shared", BOOL)]
)


def selected():
    a = d.read(d.CYCLES)
    small = d.read(d.RESULTS)
    raw = d.read(mixed.RESULTS)
    if (
        small["cycles"] != d.digest(d.CYCLES)
        or small["launches"] != d.digest(d.TEST)
        or small["plan"] != design.SMALL
        or small["protocol"] != d.PIN
        or small["audit"] != d.digest(d.AUDIT)
        or raw["choices"] != scan.PICK
        or raw["motion_report"] != d.digest(mixed.REPORT)
        or raw["stationary_report"] != d.digest(scan.REPORT)
        or a["protocol"] != d.PIN
    ):
        raise ValueError("Inconsistent assessments")
    return small, raw


def tasks():
    a, b = design.specification()
    s, r = selected()
    motion = f.settings()
    fixture = d.read(base.LIGHT)
    for tag, plan, settings, answer in (
        ("size", a, dict(spec=d.settings(), service=motion, fixture=fixture), s),
        (
            "mixed",
            b,
            dict(spec=scan.t.settings(), service=motion),
            dict(scan=d.read(scan.REPORT), motion=r),
        ),
    ):
        yield (
            "tasks",
            tag,
            pa.Table.from_pylist(
                [
                    dict(
                        id=tag, rules=encoded(settings), plan=encoded(plan), results=encoded(answer)
                    )
                ],
                schema=base.TASKS,
            ),
        )


def fields():
    _, plan = design.specification()
    scan.verify(plan, scan.REPORT, scan.RAW)
    data = base.compressed(scan.RAW, 38_000_000)
    out = []
    for name in plan["drawings"]:
        for n in (16, 64):
            for i, pair in enumerate(data[name][str(n)]):
                for sign, c in zip((1, -1), pair, strict=True):
                    out.append(
                        dict(
                            body=name,
                            per_pitch=n,
                            index=i,
                            load_pN_nm=sign * 925,
                            **dict(zip(scan.FIELDS, c, strict=True)),
                        )
                    )
    if len(out) != 53760:
        raise ValueError("Incomplete angle grid")
    table = pa.Table.from_pylist(out, schema=EQUILIBRIA)
    checks = result.curves(table.to_pylist(), plan["drawings"])
    original = d.read(scan.REPORT)["per_drawing"]
    for name, groups in checks.items():
        if any(original[name]["grids"][k][x] != v for k, r in groups.items() for x, v in r.items()):
            raise ValueError("Changed static comparison")
    return table


def reused():
    earlier = d.read(d.EARLIER)
    lighter = d.read(d.RELAXED)
    out = {}
    for core in d.settings()["bodies"]:
        old = earlier if core in ("reference", "ring") else lighter
        out["963." + core] = dict(readings=old["readings"][core], failure=None)
    return out


def trials():
    plan = d.read(d.PLAN)
    data = base.compressed(d.TRACES, 6_000_000)
    controls = reused()
    sizes = d.read(d.CYCLES)
    if len(data) != 36 or set(data) & set(controls) or sizes["plan"] != design.SMALL:
        raise ValueError("Wrong cycle submissions")
    combined = {**controls, **data}
    if set(combined) != set(plan["drawings"]):
        raise ValueError("Missing cycle")
    verdicts = d.read(d.RESULTS)["elastic"]
    cfg = d.read(base.LIGHT)
    header = []
    readings = {}
    offset = 0
    for uid in plan["drawings"]:
        trial = combined[uid]
        grade = result.small_rim.elastic.assess(cfg, trial)
        if grade != verdicts[uid]:
            raise ValueError("Cycle result differs")
        rec = trial["readings"]
        readings[uid] = rec
        header.append(
            dict(
                body=uid,
                offset=offset,
                planned=9,
                saved=len(rec),
                failure=trial["failure"],
                verdict=encoded(grade),
                prior=uid in controls,
            )
        )
        offset += len(rec)
    if offset != sizes["points"] + 36:
        raise ValueError("Wrong number of repeated states")
    return (
        pa.Table.from_pylist(header, schema=TRIALS),
        base.cycle_table(dict(readings=readings)),
        readings,
    )


def states(root, readings):
    """Store by gear, retaining a possibly empty prefix in the trial table."""
    plan = d.read(d.PLAN)["drawings"]
    new = (
        d.read(d.CYCLES)["drawings"] if any(not uid.startswith("963.") for uid in readings) else {}
    )
    for uid, items in readings.items():
        desc = plan[uid]
        label = desc["name"]
        if desc["mask"] != 963:
            source = Path("small-rim-states") / uid
            key = new[uid]["key"]
        elif label in ("reference", "ring"):
            source = Path("compliance-points")
            key = label
        else:
            source = Path("nominee-points") / label
            key = d.read(d.RELAXED)["drawings"][label]["source"]
        if not (root / source).resolve(strict=True).is_relative_to(root):
            raise ValueError("Unexpected state directory")
        rows = []
        for i, record in enumerate(items):
            path = root / source / f"{key}.{i}.bin"
            n = desc["follower_atoms"]
            if path.is_symlink() or path.stat().st_size != 48 * n or record["index"] != i:
                raise ValueError("Missing or misidentified state")
            data = gear_states.array(n, path.read_bytes(), record["state_sha256"])
            rows.append(
                dict(
                    body=uid,
                    index=i,
                    state_sha256=record["state_sha256"],
                    positions_angstrom=data[:, :3].tolist(),
                    forces_eV_A=data[:, 3:].tolist(),
                )
            )
        if rows:
            yield pa.Table.from_pylist(rows, schema=base.STATES)


def launches(data, layouts, study):
    if study not in ("mixed", "size"):
        raise ValueError("Unknown motion grid")
    line = {x["id"]: x for x in layouts.to_pylist()}
    indices = {k: i for i, k in enumerate(line)}
    records = []
    cases = {i: {(k, s): v for k, s, v in f.cases(2, i)} for i in range(8)}
    for q in data:
        key = q["key"]
        if study == "size":
            panel, name, mount, opening = key
        else:
            panel, opening, name = key
            mount = "fixed"
        desc = line[name]
        start, register, _ = result.tooth_motion.indices(opening)
        installation = f.tandem.Mount(
            next(x["span_A"] for x in desc["mounts"] if x["name"] == mount), -5.75, register
        )
        label = f"{name}.{panel}.{mount}.{opening}"
        for (drive, condition), entry in zip(result.OPTIONS, q["records"], strict=True):
            val = entry["result"]
            case = cases[start][drive, condition]
            raw = base.two.measurement(
                label,
                indices[name],
                drive,
                base.api.STARTS.index(condition),
                installation,
                case,
                f.mode(panel),
                val,
            )
            judged = result.five_loads.measure(
                dict(key=[panel, name, 2, start, drive, condition], result=val),
                f.settings(),
                desc["moment_Da_A2"],
            )
            if judged.pop("passed") != val["admissible"]:
                raise ValueError("Different pass criteria")
            same = name in (design.api.REFERENCE, "963." + design.api.BODY) and opening < 8
            earlier = name in ("963.reference", "963.ring")
            records.append(
                dict(
                    **raw,
                    panel=panel,
                    body=name,
                    load_index=2,
                    start=condition,
                    reused=earlier,
                    shared=same,
                    mount=mount,
                    opening=opening,
                    within_budget_pass=judged.pop("ok"),
                    **judged,
                    result_json=encoded(val),
                )
            )
    table = pa.Table.from_pylist(records, schema=LAUNCHES)
    it = result.grouped(table.to_pylist(), study, line, f.settings())
    if any(restored != old for restored, old in zip(it, data, strict=True)):
        raise ValueError("Different records after encoding")
    return table


def drives():
    measured = size.archive(design.SMALL, None, 10, "check")
    _, motion = mixed.archive("check", None, None)
    if result.overlap(measured, motion) != 128:
        raise ValueError("Different control panel")
    geometry = design.layouts()
    for key, items in (("size", measured), ("mixed", motion)):
        yield "launches", key, launches(items, geometry[key], key)
