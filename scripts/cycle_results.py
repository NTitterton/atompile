"""Audit a paired long-horizon comparison, keeping all conditions and technical repeats together."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

import cycle_panel as panel
import cycle_trials as trials
import numpy as np
import robust_results as grading

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

SUMMARY = "cycle-evaluation.json"


def mean(xs):
    return grading.average(list(xs))


def block(xs):
    """Four operating conditions per request, or a named subset for a sensitivity analysis."""
    flat = [x for row in xs for x in row]
    ok = [x for x in flat if x["admissible"]]
    return dict(
        requests=len(xs),
        attempts=len(flat),
        passed=len(ok),
        all_passed=sum(all(x["admissible"] for x in row) for row in xs),
        delivery=mean(r["delivery"] for r in flat),
        passed_delivery=mean(r["delivery"] for r in ok),
        status=dict(Counter(r["status"] for r in flat)),
        failures=dict(Counter(f for r in flat for f in r["failed"])),
    )


def by_request(left, right):
    return [
        mean(x["delivery"] - y["delivery"] for x, y in zip(a, b, strict=True))
        for a, b in zip(left, right, strict=True)
    ]


def contrast(left, right):
    delta = by_request(left, right)
    matches = [(x, y) for a, b in zip(left, right, strict=True) for x, y in zip(a, b, strict=True)]
    common = [(x, y) for x, y in matches if x["admissible"] and y["admissible"]]
    a, b = block(left), block(right)
    diff = mean(delta)
    if not math.isclose(diff, a["delivery"] - b["delivery"], rel_tol=0, abs_tol=1e-14):
        raise ValueError("Unbalanced conditioning")
    return dict(
        left=a,
        right=b,
        difference=diff,
        won=sum(x > 0 for x in delta),
        tied=sum(x == 0 for x in delta),
        lost=sum(x < 0 for x in delta),
        gained=a["passed"] - len(common),
        dropped=b["passed"] - len(common),
        common=len(common),
        common_left=mean(x["delivery"] for x, y in common),
        common_right=mean(y["delivery"] for x, y in common),
        identical=sum(x["token"] == y["token"] for x, y in matches),
    )


def groups(data):
    spec = data["settings"]["test"]
    cells = defaultdict(list)
    for j, r in enumerate(data["requests"]):
        b = r["brief"]
        cells[b["mesh"], b["load"], b["pitch"]].append(j)
    if len(cells) != spec["cells"] or any(
        [data["requests"][j]["slot"] for j in indices] != list(range(spec["take"]))
        for indices in cells.values()
    ):
        raise ValueError("Incomplete, unbalanced or reordered test strata")
    return cells


def summary(data, raw, outcomes):
    cfg = data["settings"]
    test = cfg["test"]
    training = cfg["training"]
    requests = data["requests"]
    n = len(requests)
    seeds = training["seeds"]
    stages = test["policies"]
    ordinary, long = training["arms"]
    strata = groups(data)
    cases = trials.CASES
    rng = np.random.default_rng(test["seed"])
    samples = [
        rng.choice(indices, (test["draws"], len(indices))) for _, indices in sorted(strata.items())
    ]
    draws = np.concatenate(samples, axis=1)
    meshes = sorted({r["brief"]["mesh"] for r in requests})
    finer = [j for j, q in enumerate(requests) if q["slot"] == 0]
    series = {}
    repeated = {}
    for _, name in panel.policies(cfg):
        main = []
        fine = []
        for req in requests:
            rows = outcomes[req["id"], req["choices"][name]]
            main.append([rows[c] for c in cases])
            if req["slot"] == 0:
                fine.append([rows[trials.FINE]])
        repeated[name] = fine
        series[name] = main

    def evaluate(names, reference):
        if len(names) != len(reference) or len(names) != len(seeds):
            raise ValueError("Unpaired seed lists")
        pairwise = [by_request(series[x], series[y]) for x, y in zip(names, reference, strict=True)]
        changes = np.asarray(pairwise)
        if changes.shape != (len(seeds), n) or not np.isfinite(changes).all():
            raise ValueError("Incomplete request contrast")
        per_query = changes.mean(axis=0)
        estimates = per_query[draws].mean(axis=1)

        def subset(indices, columns):
            def items(keys):
                return [[series[k][j][i] for i in columns] for k in keys for j in indices]

            return contrast(items(names), items(reference))

        overall = subset(range(n), range(4))
        if not math.isclose(float(per_query.mean()), overall["difference"], abs_tol=1e-14):
            raise ValueError("Averaging over actions changed the estimator")
        return dict(
            names=names,
            reference=reference,
            by_seed=[contrast(series[x], series[y]) for x, y in zip(names, reference, strict=True)],
            overall=overall,
            percentiles=np.percentile(estimates, test["percentiles"]).tolist(),
            requests=dict(
                better=int((per_query > 0).sum()),
                worse=int((per_query < 0).sum()),
                equal=int((per_query == 0).sum()),
            ),
            by_mesh={
                mesh: subset(
                    [i for i, r in enumerate(requests) if r["brief"]["mesh"] == mesh], range(4)
                )
                for mesh in meshes
            },
            by_case={k: subset(range(n), [i]) for i, k in enumerate(cases)},
        )

    def cohort(arm, stage):
        return [f"{arm}.{seed}.{stage}" for seed in seeds]

    def pool(names):
        return [row for k in names for row in series[k]]

    def profile(names):
        main = pool(names)
        small = [r for k in names for r in repeated[k]]
        initial = [[series[k][i][0]] for k in names for i in finer]
        short = [r["short"][r["choices"][k]] for k in names for r in requests]
        return dict(
            overall=block(main),
            by_short={
                label: block([row for row, s in zip(main, short, strict=True) if s == flag])
                for label, flag in (("pass", True), ("fail", False))
            },
            by_mesh={
                m: block(
                    [
                        series[k][i]
                        for k in names
                        for i, r in enumerate(requests)
                        if r["brief"]["mesh"] == m
                    ]
                )
                for m in meshes
            },
            half_step=contrast(small, initial),
        )

    labels = {stage: evaluate(cohort(long, stage), cohort(ordinary, stage)) for stage in stages}
    reference = [test["reference"]] * len(seeds)
    original = {name: evaluate(cohort(name, "selected"), reference) for name in training["arms"]}
    league = {
        name: evaluate(cohort(name, "selected"), cohort(name, "sft")) for name in training["arms"]
    }
    profiles = {
        f"{arm}.{stage}": profile(cohort(arm, stage))
        for arm in training["arms"]
        for stage in stages
    }
    ref = test["reference"]
    profiles[ref] = profile([ref])
    if any(
        q["half_step"]["gained"] + q["half_step"]["dropped"] > q["half_step"]["left"]["attempts"]
        for q in profiles.values()
    ):
        raise ValueError("Bad step comparison")
    return dict(
        study=cfg["version"],
        primary=test["primary"],
        requests=n,
        policies=len(series),
        proposals=n * len(series),
        measurements=len(raw),
        status=dict(Counter(x["status"] for x in raw.values())),
        steps=sum(x["steps"] for x in raw.values()),
        assigned=sum(len(r) for r in outcomes.values()),
        unique_proposals=len(outcomes),
        scored=len(series) * (4 * n + len(finer)),
        short_solvable=sum(r["solvable"] for r in requests),
        readings=fingerprint({k.token: r for k, r in raw.items()}),
        labels=labels,
        league=league,
        profiles=profiles,
        against_v1=original,
    )


def replay(folder):
    report = panel.read(folder / SUMMARY)
    data, raw, outcomes = trials.recover(folder, report)
    result = summary(data, raw, outcomes)
    if result != report["results"]:
        raise ValueError("Regraded outcomes differ from published results")
    return result


def run(a):
    if a.folder:
        receipt, data, raw, outcomes = trials.publish(a)
        result = summary(data, raw, outcomes)
        panel.source.write_once(a.out / SUMMARY, dict(**receipt, results=result))
    else:
        result = replay(a.out)
    print(digest(a.out / SUMMARY), result["measurements"], result["steps"], "integration steps")
    for stage, s in result["labels"].items():
        print(stage, s["overall"]["difference"], s["percentiles"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    panel.inputs(p)
    p.add_argument("folder", type=Path, nargs="?", help="Omit for offline table replay")
    p.add_argument("--out", type=Path, default=Path("reports"))
    a = p.parse_args()
    if any(
        a.out.resolve().is_relative_to(q.resolve())
        for q in (a.run, a.machines, a.folder, a.v1)
        if q
    ):
        p.error("Keep records separate from summaries")
    run(a)
