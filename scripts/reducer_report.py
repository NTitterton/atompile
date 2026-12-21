"""Recover every decision and compare scheduled torque to fixed torque on unseen installations."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import reducer_match as match
import reducer_policy as policy
import support_report as audit

from atompile.fetch import atomic_json, digest

ROLES = (*match.ARMS, "original")
PAIRS = (("scheduled", "fixed"), ("scheduled", "original"), ("fixed", "original"))
READINGS = "reducer-game.csv"
REPORT = "reducer-game.json"


def same(a, b):
    """Allow only last-place drift in the game solver on a different BLAS."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return math.isclose(a, b, abs_tol=1e-10, rel_tol=0)
    return a == b


def distinct(data, prior):
    """Do not count a cached nominal measurement as another integration."""
    available = match.index(prior)
    here = match.index(data)
    used = [key for key in here if key in available]
    if used != data["plan"]["reused"] or any(here[k] != available[k] for k in used):
        raise ValueError("Mismatched reused trials")
    return dict(
        runs=len(here),
        passed=sum(r["run"]["admissible"] for r in here.values()),
        status=dict(Counter(r["run"]["status"] for r in here.values())),
        reused=len(used),
        steps=sum(r["run"]["steps"] for r in here.values()),
        fresh_steps=sum(r["run"]["steps"] for k, r in here.items() if k not in available),
    )


def connect(cfg, labels, data, phase):
    """Map the three policy names to readings, sharing a measurement if actions coincide."""
    frames = match.frames(cfg, phase)
    lookup = match.index(data)
    links = {k: [] for k in lookup}
    results = {}
    for dt in cfg[phase]["dt_ps"]:
        arms = results[str(dt)] = {}
        for name, p in labels.items():
            values = arms[name] = {}
            for i, t in frames.items():
                key = match.signed(
                    match.job(match.action(cfg, p, t), i, t, dt, cfg[phase]["pitches"])
                )
                links[key].append(name)
                values[i] = lookup[key]["run"]
    if any(not group for group in links.values()):
        raise ValueError("Unused trial")
    return links, results


def changes(a, b):
    return {name: audit.paired(list(a[name].values()), list(b[name].values())) for name in ROLES}


def compare(cfg, readings):
    frames = match.frames(cfg, "test")
    kind = [t.condition for i, t in frames.items() if i]
    primary, finer = map(str, cfg["test"]["dt_ps"])
    by_step = {}
    for dt in (primary, finer):
        arms = readings[dt]
        fresh = {k: {i: r for i, r in v.items() if i} for k, v in arms.items()}
        trials = {k: list(x.values()) for k, x in fresh.items()}
        detail = {}
        for role, rows in trials.items():
            detail[role] = dict(
                **audit.summary(rows),
                passed_ids=[i for i, r in fresh[role].items() if r["admissible"]],
                by_condition={
                    name: audit.summary([r for r, c in zip(rows, kind, strict=True) if c == name])
                    for name in sorted(set(kind))
                },
            )
        pairs = {}
        for name, other in PAIRS:
            a, b = trials[name], trials[other]
            pair = audit.paired(a, b)
            if name == "scheduled" and other == "fixed" and dt == primary:
                pair["interval"] = audit.bootstrap(dict(evaluation=cfg["test"]), a, b, kind)
            pairs[f"{name}_minus_{other}"] = pair
        by_step[dt] = dict(
            arms=detail,
            contrasts=pairs,
            nominal={k: audit.summary([v[0]]) for k, v in arms.items()},
        )
    test = {
        k: {name: {i: x for i, x in rows.items() if i} for name, rows in a.items()}
        for k, a in readings.items()
    }
    return dict(steps=by_step, refined_minus_primary=changes(test[finer], test[primary]))


def long_runs(readings, lookup, links):
    detail = {}
    for dt, arms in readings.items():
        detail[dt] = {
            k: dict(
                **audit.summary(list(v.values())),
                passed_ids=[i for i, m in v.items() if m["admissible"]],
            )
            for k, v in arms.items()
        }
    return dict(
        steps=detail,
        trials=[
            dict(
                index=r["index"],
                dt_ps=r["run"]["dt_ps"],
                roles=links[k],
                peaks=r.get("peaks", []),
                failures=r["run"]["failures"],
            )
            for k, r in lookup.items()
        ],
    )


def row(phase, key, r, roles, cached):
    fields = audit.original.flat(phase, r)
    fields["host"] = "Linux"
    return dict(
        index=r["index"],
        roles=" ".join(roles),
        reused=cached,
        delivery_with_failures=match.drive.value(r["run"]),
        task_sha256=key,
        result_sha256=match.fingerprint(r),
        **fields,
    )


def decision(cfg, root, name):
    actual = policy.decision(cfg, root, name)
    path = root / (name + ".json")
    saved = match.read(path)
    if not same(actual, saved):
        raise ValueError("Unable to reproduce " + name)
    return dict(sha256=digest(path), **saved)


def summarize(cfg, root, prior, through):
    result = dict(
        protocol=digest(match.PLAN),
        snapshot=cfg["snapshot"],
        stages={},
        scripts={
            f: digest(Path("scripts", f))
            for f in (
                "reducer_match.py",
                "reducer_policy.py",
                "reducer_report.py",
                "long_reducer_game.py",
                "support_report.py",
                "long_flywheel.py",
                "flywheel_report.py",
            )
        },
        solver=digest(Path(policy.game.__file__)),
    )
    if digest(prior / "calibration.json") != cfg["calibration"]:
        raise ValueError("Unexpected reference")
    calibration = match.read(prior / "calibration.json")
    reuse = {"development": calibration}
    out = []
    for phase in match.PHASES[: match.PHASES.index(through) + 1]:
        data = match.verified(cfg, phase, root)
        plan = data["plan"]
        if phase != "duration" and plan["sources"] != calibration["sources"]:
            raise ValueError("Unexpected simulator change")
        reference = reuse.get(phase, dict(rows=[]))
        result["stages"][phase] = dict(
            sha256=digest(root / (phase + ".json")),
            id=data["id"],
            outcomes=data["sha256"],
            plan=plan,
            **distinct(data, reference),
        )
        lookup = match.index(data)
        links = {k: [] for k in lookup}
        if phase == "development":
            result["shortlist"] = decision(cfg, root, "shortlist")
            if len(plan["reused"]) != 54:
                raise ValueError("Wrong calibration reuse")
        if phase == "validation":
            reuse["test"] = data
            result["selection"] = decision(cfg, root, "selection")
            result["builds"] = {name: v[0] for name, v in result["selection"]["choices"].items()}
            result["builds"]["original"] = cfg["benchmark"]
        if phase in ("test", "duration"):
            links, readings = connect(cfg, result["builds"], data, phase)
            if phase == "test":
                result["comparison"] = compare(cfg, readings)
            else:
                result["duration"] = long_runs(readings, lookup, links)
        out.extend(row(phase, k, r, links[k], k in plan["reused"]) for k, r in lookup.items())
    result.update(
        measurements=len(out),
        new_integrations=sum(not r["reused"] for r in out),
        new_steps=sum(r["steps"] for r in out if not r["reused"]),
    )
    return result, out


def save(folder, report, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / READINGS
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report["sha256"] = digest(path)
    atomic_json(folder / REPORT, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=match.RUNS)
    p.add_argument("--prior", type=Path, default=match.drive.RUNS)
    p.add_argument("--through", choices=match.PHASES, default="duration")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if any(args.out.resolve().is_relative_to(x.resolve()) for x in (args.root, args.prior)):
        p.error("Keep the report outside the measurement tree")
    summary, table = summarize(match.setup(), args.root, args.prior, args.through)
    save(args.out, summary, table)
    print(summary["measurements"], summary["new_integrations"], summary["new_steps"])
    if "comparison" in summary:
        for dt, m in summary["comparison"]["steps"].items():
            print(dt, m["contrasts"]["scheduled_minus_fixed"]["difference"])
