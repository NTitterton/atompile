"""Regrade reverse motion including an extra charge for preparing the initial contact."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import feedback_results as energy
import numpy as np
import parked_drive as study
import support_report as grades

from atompile.fetch import atomic_json, digest

REPORT = "parked-drive.json"
TABLE = "parked-drive.csv"
ARCHIVE = "parked-drive-runs.json.gz"


def surcharge(row, control):
    """Never pay out a credit for a lower initial energy, or erase a failure."""
    m = row["run"]
    if (row["index"], row["trial"], row["parking_error"]) != (
        control["index"],
        control["trial"],
        control["parking_error"],
    ) or control["offset"] != 0:
        raise ValueError("Expected the same installation and zero-offset reference")
    if "initial_contact_ev" not in row or "initial_contact_ev" not in control:
        return None, None if m["admissible"] else 0.0
    added = max(0.0, row["initial_contact_ev"] - control["initial_contact_ev"])
    if not m["admissible"]:
        return added, 0.0
    total = m["positive_work_ev"] + max(0.0, -m["delta_energy_ev"]) + added
    return added, m["load_work_ev"] / total


def interval(cfg, x, y, starts):
    """Resample the paired installation, stratified by starting tooth."""
    n = cfg["test"]["draws_per_tooth"]
    obj = cfg["test"]["bootstrap"]
    rng = np.random.default_rng(obj["seed"])
    cols = np.array([a - b for a, b in zip(x, y, strict=True)])
    if (
        len(starts) != len(cols)
        or len(cols) != len(cfg["starts"]) * n
        or not np.isfinite(cols).all()
    ):
        raise ValueError("Invalid paired deliveries")
    draws = np.zeros(obj["draws"])
    for tooth in cfg["starts"]:
        values = cols[np.array(starts) == tooth]
        if len(values) != n:
            raise ValueError("Changed number of starts for one tooth")
        draws += rng.choice(values, size=(len(draws), n)).sum(1)
    return np.quantile(draws / len(cols), obj["quantiles"]).tolist()


def all_or_none(values):
    return grades.avg(values) if None not in values else None


def analyze(cfg, phase, dt, rows, options):
    items = [r for r in rows if r["run"]["dt_ps"] == dt]
    indices = cfg[phase].get("indices", list(range(32)))
    table = {(r["index"], r["offset"]): r for r in items}
    if len(items) != len(table) or set(table) != {
        (i, x) for i in indices for x in options.values()
    }:
        raise ValueError("Incomplete arms")
    starts = [table[i, 0]["trial"]["start"] for i in indices]
    ref = [table[i, 0]["run"] for i in indices]
    baseline = [grades.study.value(m) for m in ref]
    out = {}
    for name, value in options.items():
        selected = [table[i, value] for i in indices]
        trials = [r["run"] for r in selected]
        scored = [grades.study.value(m) for m in trials]
        pair = grades.paired(trials, ref)
        if phase == "test":
            pair["interval"] = interval(cfg, scored, baseline, starts)
        costs, adjusted = zip(*(surcharge(r, table[r["index"], 0]) for r in selected), strict=True)
        detail = all_or_none(adjusted)
        if detail is not None and detail > grades.avg(scored) + 1e-10:
            raise ValueError("Unphysical gain after surcharge")
        out[name] = dict(
            offset=value,
            **grades.summary(trials),
            passed_ids=[r["index"] for r in selected if r["run"]["admissible"]],
            by_tooth={
                str(t): [
                    sum(x["admissible"] for x, q in zip(trials, starts, strict=True) if q == t),
                    starts.count(t),
                ]
                for t in cfg["starts"]
            },
            minus_original=pair,
            mean_surcharge_ev=all_or_none(costs),
            max_surcharge_ev=max((x for x in costs if x is not None), default=None),
            scored_with_surcharge=detail,
            contact_missing=costs.count(None),
            stalled=sum(
                abs(m["late_throughput"]) < 0.01 for m in trials if m["status"] == "completed"
            ),
            mean_first_pitch_progress=all_or_none(
                [r.get("first_pitch_progress") for r in selected]
            ),
        )
    return out


def summarize(data, through):
    cfg = study.settings()
    phases = study.PHASES[: study.PHASES.index(through) + 1]
    if set(data) != {"selection", *phases}:
        raise ValueError("Unexpected experiment stages")
    decision = data["selection"]
    options = dict(**cfg["cases"], selected=decision["angle"])
    recap = dict(program=cfg, selection=decision, through=through, stages={})
    engines = set()
    flat = []
    for phase in phases:
        record = data[phase]
        calibrating = phase == "calibration"
        rows = study.verified(cfg, phase, None if calibrating else decision, record)
        if calibrating and study.choose(cfg, rows) != decision:
            raise ValueError("Another angle was selected")
        engines.add((record["plan"]["binary"], study.fingerprint(record["plan"]["sources"])))
        if len(engines) != 1:
            raise ValueError("Changed calculator")
        checks = [r["contact_check"] for r in rows if "contact_check" in r]
        recap["stages"][phase] = dict(
            trials=len(rows),
            steps=sum(r["run"]["steps"] for r in rows),
            id=record["id"],
            sha256=record["sha256"],
            max_contact_difference=max(checks, default=None),
        )
        if not calibrating:
            recap[phase] = {
                str(dt): analyze(cfg, phase, dt, rows, options) for dt in cfg[phase]["dt_ps"]
            }
        base = {(r["index"], r["run"]["dt_ps"]): r for r in rows if r["offset"] == 0}
        for r in rows:
            control = base[r["index"], r["run"]["dt_ps"]]
            extra, adjusted = surcharge(r, control)
            fields = grades.original.flat(phase, r)
            fields.update(host="Mac")
            fields.pop("controller")
            flat.append(
                dict(
                    index=r["index"],
                    offset=r["offset"],
                    error_teeth=r["parking_error"],
                    initial_contact_ev=r.get("initial_contact_ev"),
                    first_pitch_progress=r.get("first_pitch_progress"),
                    surcharge_ev=extra,
                    with_surcharge=adjusted,
                    delivery_with_failures=grades.study.value(r["run"]),
                    result_sha256=study.fingerprint(r),
                    **fields,
                )
            )
    recap["trials"] = len(flat)
    recap["steps"] = sum(x["steps"] for x in flat)
    if through != "calibration":
        for k in ("test", "jitter", "duration"):
            if k not in recap:
                continue
            for scores in recap[k].values():
                u = scores["original"]
                if not math.isclose(u["score"], u["scored_with_surcharge"], abs_tol=1e-9):
                    raise ValueError("Wrong extra cost for the reference")
    return recap, energy.flat(flat)


def verify(folder):
    ref = grades.read(folder / REPORT)
    if digest(folder / ARCHIVE) != ref["archive"] or digest(folder / TABLE) != ref["csv"]:
        raise ValueError("Wrong trial table or archive")
    with gzip.open(folder / ARCHIVE, "rt", encoding="utf8") as stream:
        data = json.load(stream)
    results, csv = summarize(data, ref["through"])
    if results != {k: ref[k] for k in results} or csv != (folder / TABLE).read_bytes():
        raise ValueError("Cannot reconstruct comparison")
    return ref


def save(root, through, folder):
    keys = ["selection", *study.PHASES[: study.PHASES.index(through) + 1]]
    records = {name: grades.read(root / (name + ".json")) for name in keys}
    result, table = summarize(records, through)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / TABLE).write_bytes(table)
    with (
        (folder / ARCHIVE).open("wb") as out,
        gzip.GzipFile(fileobj=out, mode="wb", mtime=0, filename="", compresslevel=6) as payload,
    ):
        payload.write(json.dumps(records, separators=(",", ":"), allow_nan=False).encode())
    atomic_json(
        folder / REPORT,
        dict(**result, csv=digest(folder / TABLE), archive=digest(folder / ARCHIVE)),
    )
    return verify(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=study.RUNS)
    p.add_argument("--through", choices=study.PHASES, default="duration")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    report = verify(args.out) if args.verify else save(args.raw, args.through, args.out)
    print(report["trials"], "trials", report["steps"], "steps", report["csv"])
