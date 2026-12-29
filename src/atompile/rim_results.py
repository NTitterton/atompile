"""Regrade both Gear Rims exercises from public tables, preserving paired starts."""

from __future__ import annotations

import json
import math
from collections import Counter

from . import five_loads, gear_rims, small_rim, tooth_motion, torque
from .shim_results import rows

COARSE, FINE = 16, 64
STOPS = ("no seat", "endpoint", "no bracket", "unstable", "gap", "phase", "support")
PHYSICAL = (
    *torque.RESULTS,
    "phase_std_teeth",
    "ideal_work_ev",
    "target_driver_rad_ps",
    "torque_pn_nm",
    "driver_inertia_ev_ps2",
    "follower_inertia_ev_ps2",
    "drag_ev_ps",
)
OPTIONS = tuple((d, s) for d in tooth_motion.DRIVES for s in tooth_motion.STARTS)


def task(db, split):
    (row,) = rows(db, "tasks", split)
    if row["id"] != split or split not in ("size", "mixed"):
        raise ValueError("Wrong exercise")
    return tuple(json.loads(row[k]) for k in ("rules", "plan", "results"))


def curves(records, expected):
    """Rebuild RMS errors, with no additional weight for the shared 32-point subset."""
    iterator = iter(records)
    found = {}
    for name in expected:
        groups = {k: [] for k in (16, 32, 64)}
        for n in (COARSE, FINE):
            for j in range(n * 16):
                for sign in (1, -1):
                    r = next(iterator, None)
                    if r is None or (r["body"], r["per_pitch"], r["index"], r["load_pN_nm"]) != (
                        name,
                        n,
                        j,
                        sign * 925,
                    ):
                        raise ValueError("Missing equilibrium or changed angle")
                    status = r["reason"]
                    a = r["input_pN_nm"]
                    tick = r["ticks"]
                    if status is not None and status not in STOPS:
                        raise ValueError("Unknown stop")
                    if status in STOPS[:4]:
                        if any(
                            r[x] is not None
                            for x in (
                                "lag",
                                "input_pN_nm",
                                "ticks",
                                "support_nN",
                                "gap",
                                "imbalance_pN_nm",
                            )
                        ):
                            raise ValueError("Missing seat with equilibrium values")
                    else:
                        if (
                            type(tick) is not int
                            or not all(
                                type(r[x]) in (float, int) and math.isfinite(r[x])
                                for x in (
                                    "lag",
                                    "input_pN_nm",
                                    "support_nN",
                                    "gap",
                                    "imbalance_pN_nm",
                                )
                            )
                            or r["gap"] < 0
                            or r["support_nN"] < 0
                            or abs(r["lag"]) > 0.35
                            or abs(r["imbalance_pN_nm"]) > 1e-5
                            or tick != round((a - sign * 462.5) * 1000)
                        ):
                            raise ValueError("Inconsistent signed torque error")
                        tag = (
                            "gap"
                            if r["gap"] < 0.62
                            else "phase"
                            if abs(r["lag"]) > 0.30
                            else "support"
                            if r["support_nN"] > 8
                            else None
                        )
                        if status != tag:
                            raise ValueError("Changed limit")
                    groups[n].append(r)
                    if n == 64 and j % 2 == 0:
                        groups[32].append(r)
        summary = {}
        for n, data in groups.items():
            usable = [v for v in data if v["reason"] is None]
            ok = [v["ticks"] for v in usable]
            square = sum(y * y for y in ok)
            summary[str(n)] = dict(
                total=len(data),
                misses=len(data) - len(ok),
                squared_ticks=square,
                stops=dict(Counter(v["reason"] for v in data if v["reason"] is not None)),
                rms_pN_nm=math.sqrt(square / len(ok)) / 1000 if ok else None,
                worst_pN_nm=max((abs(x) for x in ok), default=0) / 1000 if ok else None,
                peak_support_nN=max((v["support_nN"] for v in usable), default=None),
                min_gap=min((v["gap"] for v in usable), default=None),
                peak_lag=max((abs(v["lag"]) for v in usable), default=None),
                residual_pN_nm=max((abs(v["imbalance_pN_nm"]) for v in usable), default=None),
                signed=[
                    dict(
                        misses=sum(v["reason"] is not None for v in part),
                        loss=sum(v["ticks"] ** 2 for v in part if v["reason"] is None),
                    )
                    for part in (data[::2], data[1::2])
                ],
            )
        found[name] = summary
    if next(iterator, None) is not None:
        raise ValueError("Extra equilibrium")
    return found


def stationary(db):
    _, plan, answer = task(db, "mixed")
    # Order follows the archive's layout table, not the sorted keys of the plan.
    names = [r["id"] for r in rows(db, "layouts", "mixed")]
    if set(names) != set(plan["drawings"]) or len(names) != len(set(names)):
        raise ValueError("Unexpected stationary panel")
    values = curves(rows(db, "equilibria", "mixed"), names)
    tables = gear_rims.search_table(db)
    for name, grid in values.items():
        ref = answer["scan"]["per_drawing"][name]["grids"]
        if ref != grid:
            raise ValueError("Changed full-gear equilibrium")
        if name != gear_rims.REFERENCE:
            score = plan["drawings"][name]["score"]
            if (
                score["misses"] != 0
                or gear_rims.rms(tables, name) != math.sqrt(score["squared_ticks"] / 512) / 1000
            ):
                raise ValueError("Changed local estimate")
    return values


def grouped(items, split, layouts, spec):
    """Check direction, assembly, work and credit before restoring group records."""
    if split not in ("size", "mixed"):
        raise ValueError("Unknown study")
    seen = set()
    indices = {name: i for i, name in enumerate(layouts)}
    it = iter(items)
    while True:
        first = next(it, None)
        if first is None:
            break
        records = []
        uid = first["body"]
        panel = first["panel"]
        pos = first["opening"]
        mount = first["mount"]
        key = (panel, uid, mount, pos) if split == "size" else (panel, pos, uid)
        if key in seen or panel not in tooth_motion.PANELS or uid not in layouts:
            raise ValueError("Wrong or duplicate launch group")
        seen.add(key)
        layout = layouts[uid]
        if layout["study"] != split or not layout["motions"] or (split == "size" and pos >= 8):
            raise ValueError("Unexpected launch family")
        start, _, clock = tooth_motion.indices(pos)
        span = {v["name"]: v["span_A"] for v in layout["mounts"]}.get(mount)
        if span is None:
            raise ValueError("Different mounting")
        for j, (drive, state) in enumerate(OPTIONS):
            item = first if not j else next(it, None)
            if item is None:
                raise ValueError("Truncated launch group")
            duration = 42 * (16 + 0.5 * (drive == "speed" and state.startswith("cold")))
            steps = math.ceil(duration / spec["panels"][panel])
            expected = dict(
                id=f"{uid}.{panel}.{mount}.{pos}",
                candidate=indices[uid],
                case=state.replace("moving", "warm"),
                shared=uid in (gear_rims.REFERENCE, "963." + gear_rims.BODY) and pos < 8,
                reused=uid in ("963.reference", "963.ring"),
                requested_steps=steps,
                dt_ps=duration / steps,
                panel=panel,
                body=uid,
                mount=mount,
                opening=pos,
                drive=drive,
                start=state,
                pitches=16,
                pitch_ps=42,
                load_index=2,
                scale=1,
                span_angstrom=span,
                axial_angstrom=-5.75,
                driver_start=start,
                clock=clock,
                cold=state.startswith("cold"),
                load_pn_nm=-925 if state.endswith("reverse") else 925,
            )
            if any(item[k] != v for k, v in expected.items()):
                raise ValueError("Wrong launch request")
            result = json.loads(item["result_json"])
            short = dict(key=[panel, uid, 2, start, drive, state], result=result)
            credit = five_loads.measure(short, spec, layout["moment_Da_A2"])
            passed = credit.pop("passed")
            ok = credit.pop("ok")
            if (
                ok is not item["within_budget_pass"]
                or passed is not result["admissible"]
                or any(
                    item[k] != result.get(k)
                    for k in (
                        "admissible",
                        "steps",
                        "status",
                        *PHYSICAL,
                        "reason",
                        "credit",
                    )
                )
                or item["failures"] != result["failed" if drive == "speed" else "failures"]
                or any(item[k] != v for k, v in credit.items())
                or result["status"] != "completed"
                and any(
                    item[k] is not None
                    for k in (
                        "power_nW",
                        "uniform_eV",
                        "variable_eV",
                        "variable_share",
                        "rms_deviation_rad_ps",
                        "mean_speed_rad_ps",
                    )
                )
                or (result["status"] != "unseated" or drive == "torque")
                and any(result[k] != item[k] for k in ("span_angstrom", "axial_angstrom", "clock"))
            ):
                raise ValueError("Changed start, delivery or score")
            records.append(dict(drive=drive, start=state, result=result))
        yield dict(key=list(key), records=records)


def overlap(size, mixed):
    """The mask 963 control occurs in both studies, including the first eight pairs."""

    def collect(groups, full):
        selected = {}
        for r in groups:
            if full:
                panel, name, mount, pos = r["key"]
                match = name == "963." + gear_rims.BODY and mount == "fixed"
            else:
                panel, pos, name = r["key"]
                match = name == gear_rims.REFERENCE and pos < 8
            if not match:
                continue
            k = panel, pos
            if k in selected or len(r["records"]) != len(OPTIONS):
                raise ValueError("Duplicated or incomplete shared start")
            selected[k] = r["records"]
        if set(selected) != {(p, j) for p in tooth_motion.PANELS for j in range(8)}:
            raise ValueError("Missing shared start")
        return selected

    large = collect(size, True)
    small = collect(mixed, False)
    if large != small:
        raise ValueError("Different shared control measurements")
    return sum(len(v) for v in small.values())


def cycles(db, fixture):
    trial_info = list(rows(db, "trials", "size"))
    iterator = iter(rows(db, "cycles", "size"))
    old, new = {}, {}
    offset = 0
    for q in trial_info:
        name = q["body"]
        if (
            name in old
            or name in new
            or q["planned"] != 9
            or not 0 <= q["saved"] <= 9
            or q["offset"] != offset
            or (q["failure"] is None) != (q["saved"] == 9)
            or q["prior"] != name.startswith("963.")
        ):
            raise ValueError("Changed cycle identity")
        records = []
        for i in range(q["saved"]):
            row = next(iterator, None)
            if not row or row["body"] != name or row["index"] != i:
                raise ValueError("Missing cycle point")
            y = dict(row)
            y.pop("body")
            y["solver"] = json.loads(y.pop("solver_json"))
            records.append(y)
        entry = dict(readings=records, failure=q["failure"])
        if small_rim.elastic.assess(fixture, entry) != json.loads(q["verdict"]):
            raise ValueError("Changed deflection result")
        if q["prior"]:
            old[name] = records
        else:
            new[name] = entry
        offset += len(records)
    if next(iterator, None) is not None or len(old) != 4 or len(new) != 36:
        raise ValueError("Wrong number of cyclic measurements")
    return old, new


def assess(db):
    """Recompute the two motion reports, the Small Rim cycle grades and the overlap."""
    control, small, expected = task(db, "size")
    rules, program, answer = task(db, "mixed")
    spec = rules["service"]
    if control["service"] != spec:
        raise ValueError("Changed service")
    collections = {}
    for part in ("size", "mixed"):
        known = {z["id"]: z for z in rows(db, "layouts", part)}
        collections[part] = list(grouped(rows(db, "launches", part), part, known, spec))
    n = overlap(collections["size"], collections["mixed"])
    if n != 128:
        raise ValueError("Changed shared starts")
    old, new = cycles(db, control["fixture"])
    outcome = small_rim.grade(
        control["spec"], small, control["fixture"], old, new, spec, collections["size"]
    )
    test = tooth_motion.report(program, spec, collections["mixed"])
    for target, computed in ((expected, outcome), (answer["motion"], test)):
        if any(target[k] != v for k, v in computed.items()):
            raise ValueError("Different grade from public task")
    return dict(size=outcome, mixed=test, overlap=n)
