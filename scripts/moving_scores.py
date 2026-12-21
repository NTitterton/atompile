"""Score one-step motion on exactly matched fragment calculations and retain all choices."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import moving_measure as measure
import moving_table as archive
import numpy as np
import pyarrow.parquet as pq

from atompile.fetch import atomic_json, digest

CHOICES = measure.STEPS
METHODS = measure.METHODS
ROOT = Path("runs/moving-contacts/packed")
REPEAT = Path("reports/moving-replication.json")
ACTORS = (
    "airebo",
    "stay",
    "away",
    "toward",
    "gap_rule",
    "full_force",
    "fragment_force",
    "xtb_force",
)


def read(path):
    return json.loads(path.read_bytes())


def dot(a, b):
    """Keep the dot product of three Cartesian components independent of the BLAS backend."""
    return math.fsum(float(x) * float(y) for x, y in zip(a, b, strict=True))


def norm(v):
    return math.sqrt(dot(v, v))


def mean(seq):
    x = list(seq)
    return math.fsum(x) / len(x) if x else None


def preference(deltas):
    if len(deltas) != 3 or not all(math.isfinite(x) for x in deltas):
        raise ValueError("Missing energies")
    return CHOICES[min(range(3), key=deltas.__getitem__)]


def gradient_move(f):
    return "away" if f > 0 else "toward" if f < 0 else "stay"


def methods_summary(x):
    return dict(
        n=len(x),
        choice=dict(Counter(q["choice"] for q in x)),
        away_ev=mean(q["deltas"][1] for q in x),
        toward_ev=mean(q["deltas"][2] for q in x),
        positive=sum(q["force"] > 0 for q in x),
        negative=sum(q["force"] < 0 for q in x),
        mean_projection_ev_a=mean(q["force"] for q in x),
        mean_vector_error_vs_gear_ev_a=mean(q["vector_difference"] for q in x),
        check_forces=sum(q["fd"] is not None for q in x),
        max_fd_error_ev_a=max(
            (abs(q["force"] - q["fd"]) for q in x if q["fd"] is not None), default=None
        ),
    )


def advantage(row, actor, reference="xtb"):
    target = row["calculations"][reference]
    action = row["moves"][actor]
    delta = target["deltas"][CHOICES.index(action)]
    return delta - min(target["deltas"])


def decision_stats(q, actor, reference="xtb"):
    relevant = [r for r in q if actor in r["moves"] and reference in r["calculations"]]

    def amount(r):
        return r["calculations"][reference]["deltas"][CHOICES.index(r["moves"][actor])]

    regrets = [advantage(r, actor, reference) for r in relevant]
    return dict(
        n=len(relevant),
        agree=sum(r["moves"][actor] == r["moves"][reference] for r in relevant),
        lower=sum(amount(r) < 0 for r in relevant),
        higher=sum(amount(r) > 0 for r in relevant),
        within_mev=sum(v <= 1e-3 for v in regrets),
        mean_regret_ev=mean(regrets),
        max_regret_ev=max(regrets, default=None),
        mean_delta_ev=mean(amount(r) for r in relevant),
    )


def load_table(packed, method, data, x, jobs, pin):
    folder = packed / method
    meta = read(folder / "receipt.json")
    plan = meta["plan"]
    record = folder / "points.parquet"
    if (
        plan["inputs"] != pin
        or plan["method"] != method
        or plan["script"] != digest(Path(measure.__file__))
        or plan["engine"] != digest(Path(measure.qm.__file__))
        or meta["sha256"] != digest(record)
    ):
        raise ValueError("Different input or measurements")
    reader = pq.ParquetFile(record)
    if reader.metadata.num_rows != meta["summary"]["points"] or not reader.schema_arrow.equals(
        archive.SCHEMA
    ):
        raise ValueError("Wrong table shape")
    if method == "airebo" and meta != read(REPEAT)["left"]:
        raise ValueError("Missing cross-platform check")

    def points():
        for b in reader.iter_batches(batch_size=512, use_threads=False):
            yield from b.to_pylist()

    available = defaultdict(dict)
    outcomes = Counter()
    for (j, k, spec), r in zip(
        archive.points(data, jobs, method, measure.token(plan)), points(), strict=True
    ):
        if r["method"] != method:
            raise ValueError("Changed method")
        t = data["reference"][jobs[j]["contact"]]
        h = t["center"][0]
        force = archive.checked(r, x[j], t, spec)
        outcomes[r["status"]] += 1
        if r["status"] == "computed":
            available[j][k] = (
                r["energy_ev"],
                r["projected_ev_a"],
                force[h] if force is not None else None,
            )
    if outcomes != meta["summary"]["status"]:
        raise ValueError("Lost an attempt")
    result = {}
    for j, v in available.items():
        if any(k not in v for k in CHOICES):
            continue
        energy, f, v0 = v["stay"]
        deltas = [v[k][0] - energy for k in CHOICES]
        fd = None
        if all(k in v for k in measure.SMALL):
            fd = (v["check_toward"][0] - v["check_away"][0]) / (
                2 * data["config"]["finite_difference"]["step_angstrom"]
            )
        result[j] = dict(
            force=f,
            h=v0,
            energies=[v[k][0] for k in CHOICES],
            deltas=deltas,
            fd=fd,
            choice=preference(deltas),
        )
    return meta, result


def summarize(rows):
    using = [r for r in rows if {"xtb", "airebo"} <= r["calculations"].keys()]
    info = dict(
        n=len(rows),
        paired=len(using),
        unique=len({r["geometry"] for r in using}),
        min_gap=min((r["gap"] for r in using), default=None),
        max_gap=max((r["gap"] for r in using), default=None),
        confusion=dict(Counter(r["moves"]["airebo"] + "_to_" + r["moves"]["xtb"] for r in using)),
        controls={actor: decision_stats(using, actor) for actor in ACTORS},
        methods={
            k: methods_summary([r["calculations"][k] for r in using]) for k in ("airebo", "xtb")
        },
    )
    same = sum(
        np.sign(r["calculations"]["airebo"]["force"]) == np.sign(r["calculations"]["xtb"]["force"])
        for r in using
    )
    info["same_sign"] = int(same)
    info["gear_vs_capped_sign"] = int(
        sum(np.sign(r["gear"]) == np.sign(r["calculations"]["airebo"]["force"]) for r in using)
    )
    return info


def inspect(site_id, r, m, t, x, full, methods):
    j = r["id"]
    h, c, b = t["center"]
    u = x[h] - x[b]
    gap = norm(u)
    gear = dot(full[h], u / gap)
    result = {}
    for label, points in methods.items():
        if j in points:
            z = points[j]
            result[label] = dict(z, vector_difference=norm(z["h"] - full[h]))
    moves = {method: d["choice"] for method, d in result.items()}
    moves.update({k: k for k in CHOICES})
    moves.update(gap_rule="away" if gap <= 1.65 else "toward", full_force=gradient_move(gear))
    for label, role in (("airebo", "fragment_force"), ("xtb", "xtb_force")):
        if label in result:
            moves[role] = gradient_move(result[label]["force"])
    return dict(
        site=site_id,
        frame=r["frame"],
        geometry=j,
        contact=r["contact"],
        gap=gap,
        parent=norm(x[h] - x[c]),
        gear=gear,
        calculations=result,
        moves=moves,
        **m,
    )


def partition(rows, field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return {k: summarize(v) for k, v in sorted(groups.items())}


def summary(rows, receipt):
    result = dict(measurements=receipt)
    primary = [r for r in rows if r["primary"]]
    unique = list({r["geometry"]: r for r in rows}.values())
    result.update(
        all_observations=summarize(rows),
        all_distinct=summarize(unique),
        primary=summarize(primary),
        primary_distinct=summarize(list({r["geometry"]: r for r in primary}.values())),
        bath=summarize([r for r in rows if r["stage"] == "bath"]),
        driven_start=summarize([r for r in rows if r["stage"] == "driven" and r["step"] == 0]),
        unheated=summarize([r for r in rows if r["plan"] in ("half", "zero") and r["step"] > 0]),
        primary_by_study=partition(primary, "study"),
        primary_by_plan=partition(primary, "plan"),
        primary_by_contact=partition(primary, "contact"),
        primary_near=summarize([r for r in primary if r["gap"] <= 1.65]),
        primary_far=summarize([r for r in primary if r["gap"] > 1.65]),
    )
    groups = defaultdict(list)
    for r in primary:
        groups[r["study"], r["design"], r["plan"]].append(r)
    trajectories = []
    for (study, design, plan), v in sorted(groups.items()):
        q = summarize(v)
        trajectories.append(
            dict(
                study=study,
                design=design,
                plan=plan,
                observations=len(v),
                min_gap_angstrom=q["min_gap"],
                max_gap_angstrom=q["max_gap"],
                **q["controls"]["airebo"],
            )
        )
    if any(t["n"] == 0 for t in trajectories):
        raise ValueError("No paired measurements for a trajectory")
    result.update(
        trajectory_count=len(trajectories),
        equal_trajectory_regret_ev=mean(t["mean_regret_ev"] for t in trajectories),
    )
    if "pbe" in receipt:
        tested = [r for r in rows if r["pbe"]]
        cases = []
        for r in tested:
            entry = {
                k: r[k]
                for k in [
                    "study",
                    "design",
                    "plan",
                    "time_ps",
                    "contact",
                    "geometry",
                    "gap",
                    "gear",
                ]
            }
            for k, z in r["calculations"].items():
                entry[k] = {label: z[label] for label in ("force", "deltas", "choice")}
            cases.append(entry)
        result.update(
            pbe=dict(
                n=len(tested),
                cases=cases,
                controls={
                    actor: decision_stats(tested, actor, "pbe") for actor in (*ACTORS, "xtb")
                },
            )
        )
    return result, trajectories


def analyze(inputs, packed, pin, include_pbe):
    data, x, jobs = measure.inputs(inputs, pin)
    full = np.load(inputs / "forces.npy", allow_pickle=False)
    if (
        full.shape != (len(data["records"]), data["config"]["native"], 3)
        or not np.isfinite(full).all()
    ):
        raise ValueError("Missing forces from full gears")
    receipts = {}
    methods = {}
    for method in METHODS if include_pbe else METHODS[:2]:
        receipts[method], methods[method] = load_table(packed, method, data, x, jobs, pin)
    rows = []
    for i, r in enumerate(data["records"]):
        if "excluded" in r:
            raise ValueError("Handle excluded geometries before analyzing")
        m = data["frames"][r["frame"]]
        t = data["reference"][r["contact"]]
        rows.append(inspect(i, r, m, t, x[r["id"]], full[i], methods))
    report, traces = summary(rows, receipts)
    return data, x, full, rows, report, traces


def write(out, report, traces):
    out.mkdir(exist_ok=True, parents=True)
    table = out / "moving-trajectories.csv"
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(traces[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(traces)
    report.update(table=digest(table), replication=digest(REPEAT), analysis=digest(Path(__file__)))
    atomic_json(out / "moving-contacts.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=measure.INPUTS)
    p.add_argument("--packed", type=Path, default=ROOT)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--without-pbe", action="store_true")
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(z.resolve()) for z in [a.inputs, a.packed]):
        p.error("Keep results separate")
    *_, report, traces = analyze(a.inputs, a.packed, a.sha256, not a.without_pbe)
    write(a.out, report, traces)
    print(report["primary"]["controls"]["airebo"], report["equal_trajectory_regret_ev"])
