"""Evaluate frozen full-cycle selections, with the same 96 requests and five v1 choices."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cycle_panel as panel
import cycle_results as metrics
import cycle_trials as trials
import league_learn as learner
import league_screen as inputs
import numpy as np
import shortlist
import shortlist_results as original

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

RESULT = "league-evaluation.json"


def predictions(folder, choices):
    spec, records, _, cert = inputs.testing(folder)
    trained = learner.check_fit(folder)
    pred = panel.read(choices)
    info = pred["inputs"]
    recomputed = learner.select(records, pred["probabilities"], spec["training"])
    keys = fingerprint([r["moves"] for r in records.values()])
    if trained["plan"]["train"]["role"] != "play":
        raise ValueError("Expected self-play fits")
    if (
        pred["fits"] != digest(folder / learner.FITS)
        or pred["shortlist"] != spec["test"]["shortlist"]
        or pred["shortlist"] != cert["shortlist"]
        or info["role"] != "test"
        or info["measurements"] != fingerprint(cert)
        or info["states"]["sha256"] != spec["test"]["input"]
        or info["order"] != fingerprint(list(records))
        or info["list_digest"] != keys
        or info["requests"] != len(records)
        or recomputed != pred["choices"]
        or pred["sha256"] != fingerprint(recomputed)
    ):
        raise ValueError("Different decision table or test set")
    return spec, recomputed


def recover(folder):
    data = shortlist.recover(folder)
    previous = panel.read(folder / original.RESULT)
    grids = trials.virtual_grids()
    jobs, links = shortlist.schedule(data, grids)
    plan = previous["plan"]
    if (
        plan != shortlist.identify(data, jobs, plan["compiled"])
        or digest(folder / shortlist.SEAL) != previous["inputs"]
    ):
        raise ValueError("Changed shortlist schedule")
    text = trials.read(folder / original.READINGS, previous["files"][original.READINGS])
    raw = trials.decode_readings(text, jobs)
    outcomes = trials.grade(data, grids, links, raw)
    if trials.csv_text(original.grade_rows(data, outcomes)) != trials.read(
        folder / original.GRADES, previous["files"][original.GRADES]
    ) or previous["results"] != original.results(data, outcomes):
        raise ValueError("Cannot reproduce matched controls")
    return data, outcomes


def summary(data, policy, observed, spec):
    targets = spec["primary"]
    tests = data["requests"]
    if list(policy) != [r["id"] for r in tests]:
        raise ValueError("Wrong test order")
    methods = list(next(iter(policy.values())))
    if not methods or any(k.startswith("v1.") for k in methods):
        raise ValueError("Missing models or control collision")
    baseline = ("v1.first", "v1.league", "v1.learned", "v1.ceiling")
    selected = []
    for r in tests:
        opts = original.select(r, observed, data["settings"]["test"])
        picks = policy[r["id"]]
        if list(picks) != methods or not set(picks.values()) <= set(r["moves"]):
            raise ValueError("Unexpected model or selection outside fixed proposals")
        selected.append({**picks, **{k: opts[k] for k in baseline}})
    first = [i for i, r in enumerate(tests) if r["slot"] == 0]
    cells = metrics.groups(data)
    rng = np.random.default_rng(spec["seed"])
    sample = np.concatenate(
        [rng.choice(ix, (spec["draws"], len(ix))) for _, ix in sorted(cells.items())], axis=1
    )
    keys = (*methods, *baseline)
    readings = {
        k: [observed[r["id"], p[k]] for p, r in zip(selected, tests, strict=True)] for k in keys
    }
    rows = {k: [[r[c] for c in trials.CASES] for r in bundle] for k, bundle in readings.items()}
    mesh = [r["brief"]["mesh"] for r in tests]
    results = {}
    for method, bundle in rows.items():
        if max(metrics.by_request(bundle, rows["v1.ceiling"])) > 1e-14:
            raise ValueError("Selection beat its hindsight bound")
        fine = [[readings[method][i][trials.FINE]] for i in first]
        nominal = [[readings[method][i][trials.CASES[0]]] for i in first]
        cost = (
            None
            if method == "v1.ceiling"
            else 0
            if method == "v1.first" or method.startswith("prompt.")
            else 180
        )
        results[method] = dict(
            short_checks=cost,
            overall=metrics.block(bundle),
            worst_delivery=metrics.mean(min(t["delivery"] for t in r) for r in bundle),
            fine_minus_primary=metrics.contrast(fine, nominal),
            fine_flips=sum(
                a[0]["admissible"] != b[0]["admissible"] for a, b in zip(fine, nominal, strict=True)
            ),
            by_gear={
                m: metrics.block([r for i, r in enumerate(bundle) if mesh[i] == m])
                for m in sorted(set(mesh))
            },
            by_condition={
                c: metrics.block([[r[j]] for r in bundle]) for j, c in enumerate(trials.CASES)
            },
        )

    def pair(a, b):
        left, right = rows[a], rows[b]
        delta = np.asarray(metrics.by_request(left, right))
        diffs = delta[sample].mean(1)

        def subset(indexes, cases):
            def take(mat):
                return [[mat[i][j] for j in cases] for i in indexes]

            return metrics.contrast(take(left), take(right))

        return dict(
            left=a,
            right=b,
            overall=metrics.contrast(left, right),
            changes=sum(p[a] != p[b] for p in selected),
            percentiles=np.percentile(diffs, spec["percentiles"]).tolist(),
            gear={
                m: subset([i for i, s in enumerate(mesh) if s == m], range(len(trials.CASES)))
                for m in sorted(set(mesh))
            },
            condition={c: subset(range(len(tests)), [j]) for j, c in enumerate(trials.CASES)},
        )

    return dict(
        requests=len(tests),
        summary=results,
        primary=pair(*targets),
        secondary=[pair(targets[0], k) for k in spec["controls"]],
    )


def score(folder):
    spec, picks = predictions(folder, folder / learner.CHOICES)
    data, outcomes = recover(folder)
    result = summary(data, picks, outcomes, spec["test"])
    reference = panel.read(folder / original.RESULT)["results"]["summary"]
    for k, v in result["summary"].items():
        if k.startswith("v1.") and (
            v["overall"] != reference[k]["overall"]
            or v["fine_minus_primary"] != reference[k]["fine_minus_primary"]
            or v["fine_flips"] != reference[k]["changed"]
        ):
            raise ValueError("Different matched baseline")
    return dict(
        shortlist=digest(folder / original.RESULT),
        choices=digest(folder / learner.CHOICES),
        config=digest(inputs.CONFIG),
        results=result,
    )


def replay(folder, alternate):
    """Test all per-seed choices and the three-seed means against a fresh prediction file."""
    left = panel.read(folder / learner.CHOICES)
    right = panel.read(alternate)
    for k in ("fits", "inputs", "shortlist", "choices", "sha256"):
        if left[k] != right[k]:
            raise ValueError("Different selections or model")
    if set(left["probabilities"]) != set(right["probabilities"]):
        raise ValueError("Changed policy set")
    gap = max(
        float(np.abs(np.array(p) - np.array(right["probabilities"][k])).max())
        for k, p in left["probabilities"].items()
    )
    if not math.isfinite(gap) or gap > 1e-8:
        raise ValueError("Inconsistent policy probabilities")
    a, b = (predictions(folder, f) for f in (folder / learner.CHOICES, alternate))
    if a != b:
        raise ValueError("Different CPU choices")
    return dict(
        choices=left["sha256"],
        max_abs_difference=gap,
        options=sum(len(v) for v in left["choices"].values()),
        probability_entries=sum(np.size(p) for p in left["probabilities"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--compare", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.compare:
        data = replay(a.reports, a.compare)
        print(data)
        if a.out:
            panel.source.write_once(a.out, data)
    else:
        data = score(a.reports)
        panel.source.write_once(a.out or a.reports / RESULT, data)
        primary = data["results"]["primary"]
        print(primary["overall"]["difference"], primary["percentiles"])
