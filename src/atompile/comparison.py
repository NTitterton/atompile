"""Compare two machine designs from the small public tables, without a simulator."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import guide, tables
from .snapshot import Snapshot

# Match the paired draws in the four study plans. Torque transfer used the
# Fixed Gears installations and declared all-four success as its primary metric.
PLANS = {
    "fixed-gears": ("trained", "original", 2731454),
    "fixed-torque": ("trained", "original", 2731454),
    "designer-control": ("online", "frozen", 2731463),
    "motor-league": ("motor", "speed", 2731473),
}
COUNTS = {"test": 192, "refine": 24, "endurance": 32, "live": 96}
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")
DRAWS = 8192


def configure(sub):
    p = sub.add_parser("compare", help="Compare two gear designs on paired installations")
    p.add_argument("edition", help="An edition such as fixed-gears or fixed-torque")
    p.add_argument(
        "--panel", choices=tuple(COUNTS), default="test", help="Use live for motor repairs"
    )
    p.add_argument("--left", help="First design or policy, defaults to the study comparison")
    p.add_argument("--right", help="Second design or policy")
    p.add_argument("--root", type=Path, default=tables.DEFAULT, help="Parent of the edition folder")
    p.add_argument("--download", action="store_true", help="Fetch missing public tables first")
    p.add_argument("--limit-mb", type=int, default=10, help="Limit missing data with --download")
    p.add_argument("--json", action="store_true", help="Print the full result as JSON")


def plan(name, panel):
    if name not in PLANS or panel not in COUNTS:
        raise ValueError("Unknown comparison")
    if panel == "live":
        if name != "motor-league":
            raise ValueError("Use live only with motor-league")
        return "motor", "sft", 2731475
    return PLANS[name]


def read(db, name, panel):
    """Resolve physical candidates to roles, preserving aliases and the four starts."""
    split = "editor" if panel == "live" else "test"
    key = "design" if name == "fixed-torque" else "candidate"
    prefix = panel + "."
    ids = [f"{prefix}{i:04}" for i in range(COUNTS[panel])]

    def rows(table, columns=None):
        for batch in db.batches(table, split, columns=columns):
            for row in batch.to_pylist():
                if row["id"].startswith(prefix):
                    yield row

    hardware = {}
    groups = {i: {} for i in ids}
    draws = {}

    def assign(i, label, index):
        if i not in groups or label in groups[i]:
            raise ValueError("Unexpected installation or duplicate policy")
        groups[i][label] = index

    for row in rows("panels"):
        i, j = row["id"], row[key]
        if (i, j) in hardware or i not in groups:
            raise ValueError("Repeated or unexpected machine")
        hardware[i, j] = row
        if draws.setdefault(i, row["installation"]) != row["installation"]:
            raise ValueError("Different installation for the same request")
        if name == "fixed-torque":
            assign(i, j, j)
        elif name != "motor-league":
            for label in row["labels"]:
                assign(i, label, j)
    if name == "motor-league":
        for member in rows("members"):
            if member["lane"] != 0:
                raise ValueError("Expected a single candidate per policy")
            assign(member["id"], member["arm"], member[key])
    if not groups[ids[0]] or any(g.keys() != groups[ids[0]].keys() for g in groups.values()):
        raise ValueError("Missing installation or design")
    if {(i, j) for i, g in groups.items() for j in g.values()} != hardware.keys():
        raise ValueError("Unmatched physical candidate")

    torque = name in ("fixed-torque", "motor-league")
    columns = [
        "id",
        key,
        "case",
        "admissible",
        "credit",
        "load_work_ev",
        "positive_work_ev",
        "delta_energy_ev",
    ]
    if torque:
        columns.append("ideal_work_ev")
    trials = defaultdict(dict)
    for r in rows("measurements", columns):
        item = r["id"], r[key]
        if item not in hardware or r["case"] not in CASES or r["case"] in trials[item]:
            raise ValueError("Unknown or repeated start")
        trials[item][r["case"]] = r
    values = {k: recover(row, trials[k], torque) for k, row in hardware.items()}
    if panel == "live":
        if "opening" not in groups[ids[0]]:
            raise ValueError("Missing original machine in the repair panel")
        openings = [hardware[i, groups[i]["opening"]]["build"] for i in ids]
        if len({tuple(b.values()) for b in openings[:6]}) != 6 or openings != openings[:6] * 16:
            raise ValueError("Expected a balanced cycle of six openings")
    else:
        for label, j in groups[ids[0]].items():
            build = hardware[ids[0], j]["build"]
            if any(hardware[i, groups[i][label]]["build"] != build for i in ids):
                raise ValueError("A fixed machine changed between installations")
    return {label: [values[i, groups[i][label]] for i in ids] for label in groups[ids[0]]}


def recover(row, starts, torque):
    if starts.keys() != set(CASES):
        raise ValueError("Each installation needs all four starts")
    out = []
    for case in CASES:
        r = starts[case]
        ok, credit = r["admissible"], r["credit"]
        if (
            type(ok) is not bool
            or type(credit) not in (int, float)
            or not 0 <= credit <= 1.01000001
            or (not ok and credit != 0)
        ):
            raise ValueError("Invalid work credit")
        work = supply = 0.0
        if ok:
            fields = ["load_work_ev", "positive_work_ev", "delta_energy_ev"]
            if torque:
                fields.append("ideal_work_ev")
            if not all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in fields):
                raise ValueError("Missing or nonfinite energy")
            work = r["load_work_ev"]
            supply = r["positive_work_ev"] + max(0, -r["delta_energy_ev"])
            target = r["ideal_work_ev"] if torque else supply
            if not math.isfinite(work + supply + target) or min(supply, target) <= 0:
                raise ValueError("Expected finite work and positive energy supply")
            value = min(1.0, work / target) if torque else work / supply
            if not math.isclose(credit, value, rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError("Credit disagrees with work")
        out.append((ok, credit, work, supply))
    credits = [x[1] for x in out]
    mean = sum(credits) / 4
    score = (mean + min(credits)) / 2
    if row["passed"] != sum(r[0] for r in out) or any(
        not math.isclose(row[k], v, rel_tol=1e-12, abs_tol=1e-13)
        for k, v in (("score", score), ("grade", score), ("mean_credit", mean))
        if k in row
    ):
        raise ValueError("Launches disagree with the installation summary")
    return out


def measures(rows):
    ok, credit, work, supply = np.moveaxis(np.asarray(rows), -1, 0)
    ok = ok.astype(bool)
    return dict(
        ok=ok,
        work=work,
        supply=supply,
        score=(credit.mean(1) + credit.min(1)) / 2,
        complete=ok.all(1).astype(float),
        pass_rate=ok.mean(1),
        mean_credit=credit.mean(1),
    )


def estimate(a, b, seed, *, live):
    # Bound temporary memory. Keep all four launches and both methods together.
    keys = ("score", "complete", "pass_rate", "mean_credit")
    diff = np.array([a[k] - b[k] for k in keys])
    n = diff.shape[1]
    rng = np.random.default_rng(seed)
    interval = np.empty((DRAWS, len(keys)))
    for start in range(0, DRAWS, 64):
        take = rng.integers(n // 6 if live else n, size=(64, n))
        if live:
            take = take * 6 + np.arange(n) % 6
        interval[start : start + 64] = diff[:, take].mean(2).T
    bounds = np.percentile(interval, [5, 95], axis=0)
    return {
        k: dict(
            left=float(a[k].mean()),
            right=float(b[k].mean()),
            delta=float(diff[j].mean()),
            interval=bounds[:, j].tolist(),
            higher=int((diff[j] > 0).sum()),
            lower=int((diff[j] < 0).sum()),
        )
        for j, k in enumerate(keys)
    }


def summarize(name, panel, roles, left=None, right=None):
    first, second, seed = plan(name, panel)
    left, right = left or first, right or second
    if left == right or left not in roles or right not in roles:
        raise ValueError("Choose two distinct names from " + ", ".join(sorted(roles)))
    if any(len(roles[k]) != COUNTS[panel] for k in (left, right)):
        raise ValueError("Incomplete paired panel")
    a, b = measures(roles[left]), measures(roles[right])
    same = a["ok"] & b["ok"]

    def shared(z):
        if not same.any():
            return None
        load, supply = (float(z[k][same].sum()) for k in ("work", "supply"))
        return dict(load_ev=load, supply_ev=supply, fraction=load / supply)

    return dict(
        edition=name,
        panel=panel,
        left=left,
        right=right,
        installations=len(same),
        starts=int(same.size),
        seed=seed,
        draws=DRAWS,
        primary=("complete" if name == "fixed-torque" else "score")
        if panel == "test" and (left, right) == (first, second)
        else None,
        estimates=estimate(a, b, seed, live=panel == "live"),
        shared=dict(starts=int(same.sum()), left=shared(a), right=shared(b)),
        by_start={case: [int(v["ok"][:, j].sum()) for v in (a, b)] for j, case in enumerate(CASES)},
    )


def show(result):
    n, total = result["installations"], result["starts"]
    print(
        f"{result['edition']} / {result['panel']}    {n} installations, {total} starts per method"
    )
    print(f"{'':20} {result['left']:>18} {result['right']:>18}   Left minus right [90% interval]")
    for key, label, units in (
        ("complete", "All four pass", n),
        ("pass_rate", "Passing starts", total),
        ("score", "Score", None),
        ("mean_credit", "Work credit", None),
    ):
        if result["primary"] == key:
            label += " *"
        m = result["estimates"][key]
        lo, hi = m["interval"]
        values = [
            f"{round(m[k] * units)}/{units}" if units else f"{m[k]:.5f}" for k in ("left", "right")
        ]
        print(
            f"{label:20} {values[0]:>18} {values[1]:>18}   {m['delta']:+.5f} [{lo:+.5f}, {hi:+.5f}]"
        )
    if result["primary"]:
        print("* Primary comparison specified before testing.")
    print("Differences for counts are changes in the fraction passing.")
    print(
        "Work credit uses "
        + (
            "target brake work."
            if result["edition"] in ("fixed-torque", "motor-league")
            else "supplied energy."
        )
    )
    common = result["shared"]
    print(f"\nWork on the {common['starts']} starts both passed")
    if common["starts"]:
        for key in ("left", "right"):
            row = common[key]
            print(
                f"{result[key]:>18}   {row['load_ev']:.2f} eV delivered / {row['supply_ev']:.2f} eV supplied = {row['fraction']:.2%}"
            )


def run(args):
    registry = guide.read()["editions"]
    name = args.edition
    if name not in PLANS or name not in registry:
        raise ValueError(
            "Choose a published comparison from "
            + ", ".join(sorted(PLANS.keys() & registry.keys()))
        )
    plan(name, args.panel)
    split = "editor" if args.panel == "live" else "test"
    needed = ["panels", "measurements"]
    if name == "motor-league":
        needed.append("members")
    if args.download:
        tables.obtain(
            name, tables=[(t, split) for t in needed], out=args.root, limit_mb=args.limit_mb
        )
    root = args.root / name
    if not (root / "manifest.json").is_file():
        raise ValueError(f"Missing {root}. Use --download to fetch the public tables")
    db = Snapshot(root, sha256=registry[name]["manifest"])
    result = summarize(name, args.panel, read(db, name, args.panel), args.left, args.right)
    result.update(manifest=db.sha256, tables=needed, split=split)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        show(result)
