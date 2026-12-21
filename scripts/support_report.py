"""Audit support calibration and compare commissioned drives on fixed installation blocks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import drive_support as study
import flywheel_report as original
import numpy as np

from atompile.fetch import atomic_json, digest

PHASES = ("calibration", "evaluation", "duration")
METRICS = (
    "delivery_fraction",
    "mount_heat_ev",
    "positive_work_ev",
    "net_work_ev",
    "load_work_ev",
    "throughput",
    "late_throughput",
    "peak_reaction_nn",
    "peak_driver_nn",
    "peak_follower_nn",
    "energy_error_fraction",
)


def read(path):
    return json.loads(path.read_bytes())


def avg(a):
    xs = list(a)
    return math.fsum(xs) / len(xs) if xs else None


def stats(rows):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), **{k: avg(r[k] for r in rows) for k in METRICS})


def summary(rows):
    good = [r for r in rows if r["admissible"]]
    complete = [r for r in rows if r["status"] == "completed"]
    return dict(
        n=len(rows),
        passed=len(good),
        score=avg(study.value(r) for r in rows),
        credit=avg(r["credit"] for r in rows),
        failures=dict(Counter(f for r in rows for f in r["failures"])),
        passed_metrics=stats(good),
        completed_metrics=stats(complete),
        worst_peak_nn=max((r["peak_reaction_nn"] for r in complete), default=None),
    )


def paired(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Mismatched comparison")
    both = [(x, y) for x, y in zip(a, b, strict=True) if x["admissible"] and y["admissible"]]
    return dict(
        n=len(a),
        difference=avg(study.value(x) - study.value(y) for x, y in zip(a, b, strict=True)),
        gained=sum(x["admissible"] for x in a) - len(both),
        lost=sum(y["admissible"] for y in b) - len(both),
        common=len(both),
        left_common=stats([x for x, _ in both]),
        right_common=stats([y for _, y in both]),
    )


def bootstrap(cfg, rows, originals, conditions):
    protocol = cfg["evaluation"]["bootstrap"]
    v = np.asarray([study.value(x) - study.value(y) for x, y in zip(rows, originals, strict=True)])
    if Counter(conditions) != {"mount": 16, "overload": 8, "reverse": 8} or len(v) != len(
        conditions
    ):
        raise ValueError("Wrong installation frequencies")
    groups = protocol["strata"]
    if sorted(groups) != sorted(set(conditions)):
        raise ValueError("Missing stratum")
    rng = np.random.default_rng(protocol["seed"])
    samples = np.zeros(protocol["draws"])
    for key in groups:
        ids = np.flatnonzero(np.asarray(conditions) == key)
        sampled = rng.choice(ids, size=(len(samples), len(ids)))
        samples += v[sampled].sum(axis=1)
    return np.quantile(samples / len(v), protocol["quantiles"]).tolist()


def by_step(cells, choices, expected):
    found = {}
    for role, s in choices.items():
        rows = [cells[tuple(s), i] for i in expected]
        found[role] = [r["run"] for r in rows]
    return found


def analyze(cfg, choices, measurements):
    arms = {k: tuple(v) for k, v in choices.items()}
    steps = cfg["evaluation"]["steps_ps"]
    frames = list(study.fresh(cfg))
    ids = range(1, len(frames) + 1)
    conditions = [t.condition for t in frames]
    results = {}
    runs = []
    for step in steps:
        cells = {
            (tuple(r["setting"]), r["index"]): r for r in measurements if r["trial"]["dt"] == step
        }
        if len(cells) != len(set(arms.values())) * len(ids):
            raise ValueError("Incomplete setting comparison")
        raw = by_step(cells, arms, ids)
        runs.append(raw)
        detail = {}
        for role, items in raw.items():
            detail[role] = dict(
                **summary(items),
                by_condition={
                    name: summary([r for r, c in zip(items, conditions, strict=True) if c == name])
                    for name in sorted(set(conditions))
                },
                robust_minus_this=paired(raw["robust"], items),
                passed_ids=[i for i, r in enumerate(items, 1) if r["admissible"]],
            )
        pair = paired(raw["robust"], raw["original"])
        if step == steps[0]:
            pair["interval"] = bootstrap(cfg, raw["robust"], raw["original"], conditions)
        results[str(step)] = dict(arms=detail, robust_minus_original=pair)
    stability = {role: paired(runs[1][role], runs[0][role]) for role in choices}
    return dict(steps=results, refined_minus_primary=stability)


def source_checks(cfg, record, phase):
    if (
        record["config"] != study.fingerprint(cfg)
        or record["simulator"] != study.transfer.source_hashes()
    ):
        raise ValueError("Changed study")
    mod = Path(study.coupled.__file__)
    files = [
        Path(p)
        for p in (
            study.__file__,
            study.fw.__file__,
            study.fw.probe.__file__,
            study.fine.__file__,
            mod,
            Path(study.__file__).with_name("reducer_turns.py"),
            mod.with_suffix(".c"),
        )
    ]
    for path in files:
        data = path.read_bytes()
        if phase == "duration" and path.stem == "coupled":
            before, after, n = (
                (b"n>2000000", b"n>5760000", 1)
                if path.suffix == ".c"
                else (b"2_000_000", b"5_760_000", 2)
            )
            if data.count(before) != n:
                raise ValueError("Unexpected duration limits")
            data = data.replace(before, after)
        if hashlib.sha256(data).hexdigest() != record["sources"][path.name]:
            raise ValueError("Changed implementation " + path.name)
    if set(record["sources"]) - {p.name for p in files} != {"_contact.so", "_coupled.so"}:
        raise ValueError("Unexpected binaries")


def peaks(row):
    m = row["run"]
    if m["status"] != "completed":
        if "peaks" in row:
            raise ValueError("Incomplete duration")
        return []
    blocks = row["peaks"]
    n = m["steps"] // 3
    if len(blocks) != 3 or not math.isclose(
        max(b["peak_reaction_nn"] for b in blocks), m["peak_reaction_nn"], rel_tol=1e-12
    ):
        raise ValueError("Missing support maximum")
    for i, b in enumerate(blocks):
        if (
            b["interval"] != i + 1
            or b["samples"] != n + int(i == 2)
            or not n * i <= b["step_at_peak"] < n * i + b["samples"]
            or (b["over_limit"] > 0) != (b["peak_reaction_nn"] > 8)
            or not 0 <= b["over_limit"] <= b["samples"]
            or b["support"] not in ("input", "output")
            or not math.isclose(
                b["time_ps"], b["step_at_peak"] * m["dt_ps"], abs_tol=1e-8, rel_tol=1e-8
            )
            or b["max_abs_contact_delta"] > 1e-5
        ):
            raise ValueError("Invalid interval peak")
    return blocks


def row_check(task, row):
    setting, i, t = task
    m = row["run"]
    k, z, g = setting
    q = t.request()
    expected = asdict(q)
    expected.update(loads=list(q.loads), start=0)
    if (
        study.schedule_record(task) != {name: row[name] for name in ("trial", "index", "setting")}
        or t.condition != row["condition"]
        or m["request"] != expected
        or m["pitches"] != t.pitches
        or [m["stiffness_n_m"], m["damping_ratio"], m["gain"]] != [k, z, g]
        or m["cold"] != (t.condition == "reverse")
        or m["dt_ps"] != t.dt
        or row["atoms"] != 198230
        or row["passive_sites"] != 63886
        or row["axial_gap"] <= 10.71
        or m["admissible"] != (not m["failures"])
        or m["ratio"] != 0.25
        or m["clock"] != (-t.start) % 32
        or not math.isclose(m["spring_ev_a2"], k / 16.02176634, rel_tol=1e-10)
        or not math.isclose(
            m["damping_ev_ps_a2"],
            2 * z * math.sqrt(m["spring_ev_a2"] * m["mass_ev_ps2_a2"]),
            rel_tol=1e-10,
        )
    ):
        raise ValueError(f"Incorrect support, stimulus or specimen for {setting} case {i}")
    if t.pitches == 96:
        peaks(row)


def phase_check(cfg, folder, phase, lock, choices):
    source = folder / (phase + ".json")
    data = read(source)
    source_checks(cfg, data, phase)
    plan = list(study.schedules(cfg, phase, choices))
    meta = {k: data[k] for k in ("config", "sources", "simulator", "lock")}
    token = study.fingerprint(
        dict(phase=phase, **meta, jobs=[study.schedule_record(t) for t in plan])
    )
    if token != data["plan"] or data["lock"] != (None if phase == "calibration" else lock):
        raise ValueError("Changed phase plan or policy selection")
    for task, row in zip(plan, data["rows"], strict=True):
        row_check(task, row)
    return data["rows"], dict(
        **meta,
        plan=token,
        sha256=digest(source),
        rows=len(plan),
        passes=sum(r["run"]["admissible"] for r in data["rows"]),
        steps=sum(r["run"]["steps"] for r in data["rows"]),
        status=dict(Counter(r["run"]["status"] for r in data["rows"])),
    )


def readings(phase, rows, choices):
    for r in rows:
        m = r["run"]
        key = " ".join(
            k
            for k, v in choices.items()
            if v == r["setting"] and (phase != "duration" or k in ("original", "robust"))
        )
        flat = original.flat(phase, r)
        flat["host"] = "Linux"
        yield dict(
            index=r["index"],
            roles=key,
            delivery_with_failures=study.value(m),
            result_sha256=study.fingerprint(r),
            **flat,
        )


def report(cfg, folder, archive, through):
    choice_file = folder / "selection.json"
    decision = study.decision(cfg, folder)
    if decision != read(choice_file):
        raise ValueError("Selection cannot be recovered from calibration data")
    lock = digest(choice_file)
    choices = decision["choices"]
    result = dict(
        config=digest(study.PLAN),
        snapshot=cfg["snapshot"],
        decision=decision,
        selection=lock,
        stages={},
        scripts={
            name: digest(Path("scripts", name))
            for name in (
                "support_report.py",
                "flywheel_report.py",
                "long_support.py",
                "long_flywheel.py",
            )
        },
    )
    groups = {}
    table = []
    for phase in PHASES[: PHASES.index(through) + 1]:
        rows, info = phase_check(cfg, folder, phase, lock, choices)
        if phase == "evaluation" and info["sources"] != result["stages"]["calibration"]["sources"]:
            raise ValueError("Different integration builds")
        result["stages"][phase] = info
        groups[phase] = rows
        table.extend(readings(phase, rows, choices))
    if "evaluation" in groups:
        result["comparison"] = analyze(cfg, choices, groups["evaluation"])
    if "duration" in groups:
        result["extension"] = [
            dict(
                setting=r["setting"],
                index=r["index"],
                dt_ps=r["run"]["dt_ps"],
                peaks=r.get("peaks", []),
            )
            for r in groups["duration"]
        ]
    result["rows"] = len(table)
    result["steps"] = sum(r["steps"] for r in table)
    archive.mkdir(exist_ok=True, parents=True)
    csv_path = archive / "drive-support.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in table for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(table)
    result["sha256"] = digest(csv_path)
    atomic_json(archive / "drive-support.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=study.RUNS)
    p.add_argument("--through", choices=PHASES, default=PHASES[-1])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.runs.resolve()):
        p.error("Keep summaries outside the raw records")
    result = report(study.configuration(), a.runs, a.out, a.through)
    print(result["rows"], "trials", result["steps"], "steps")
    print(result["decision"]["choices"])
    if "comparison" in result:
        for key, summary in result["comparison"]["steps"].items():
            print(key, summary["robust_minus_original"]["difference"])
