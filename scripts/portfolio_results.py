"""Grade choices from short runs against independently replayed full-cycle outcomes."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import cycle_results as results
import cycle_trials as trials
import numpy as np
import portfolio

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

OUTPUT = "portfolio-results.json"
COVERAGE = "portfolio-coverage.json"


def panels(requests, choices, pool, outcomes):
    selected = {}
    bound = []
    attempts = Counter()
    tokens = set()
    selected_tokens = set()
    for req in requests:
        i = req["id"]
        codes = list(dict.fromkeys(pool[i]))
        if not codes or not set(choices[i].values()) <= set(codes) or "ceiling" in choices[i]:
            raise ValueError("Missing candidates or leaked hindsight choice")
        candidates = {c: [outcomes[i, c][case] for case in trials.CASES] for c in codes}
        tokens.update(x["token"] for k in candidates for x in candidates[k])
        best = max(candidates, key=lambda c: math.fsum(r["delivery"] for r in candidates[c]))
        bound.append(candidates[best])
        attempts[len(codes)] += 1
        for key, c in choices[i].items():
            selected.setdefault(key, []).append(candidates[c])
        selected_tokens.update(x["token"] for x in candidates[choices[i]["learned"]])
    selected["ceiling"] = bound
    if not all(len(x) == len(requests) for x in selected.values()):
        raise ValueError("Missing selections")
    return selected, dict(
        distinct_placements=sum(n * k for n, k in attempts.items()),
        unique_motions=len(tokens),
        learned_unique_motions=len(selected_tokens),
    )


def study(data, choices, pool, outcomes, protocol):
    requests = data["requests"]
    controls = protocol["controls"]
    n = len(requests)
    cells = results.groups(data)
    rng = np.random.default_rng(protocol["seed"])
    draws = np.concatenate(
        [rng.choice(idx, (protocol["draws"], len(idx))) for _, idx in sorted(cells.items())], axis=1
    )
    series, budget = panels(requests, choices, pool, outcomes)
    if set(series) != set(controls) | {"learned", "ceiling"} or draws.shape != (
        protocol["draws"],
        n,
    ):
        raise ValueError("Unexpected policy list or imbalance in strata")

    def contrast(other):
        left, right = series["learned"], series[other]

        def extract(keys, cols):
            def smaller(p):
                return [[p[j][k] for k in cols] for j in keys]

            return results.contrast(smaller(left), smaller(right))

        def subset(key):
            groups = [r["brief"][key] for r in requests]
            return {
                v: extract([i for i, q in enumerate(groups) if q == v], range(4))
                for v in sorted(set(groups))
            }

        delta = np.asarray(results.by_request(left, right))
        overall = results.contrast(left, right)
        if (
            len(delta) != n
            or not np.isfinite(delta).all()
            or (other == "ceiling" and any(delta > 1e-14))
        ):
            raise ValueError("Inconsistent paired comparison")
        interval = np.percentile(delta[draws].mean(axis=1), protocol["percentiles"])
        return dict(
            overall=overall,
            percentiles=interval.tolist(),
            by_gear=subset("mesh"),
            by_goal=subset("goal"),
            by_condition={c: extract(range(n), [k]) for k, c in enumerate(trials.CASES)},
        )

    summary = {name: results.block(rows) for name, rows in series.items()}
    comparisons = {k: contrast(k) for k in controls + ["ceiling"]}
    return dict(
        primary=protocol["primary"],
        requests=n,
        **budget,
        summary=summary,
        learned_minus=comparisons,
    )


def coverage(requests, choices, outcomes, policies):
    """Count attainable passes separately from maximizing delivery with hindsight."""

    def summarize(items, names):
        counts = Counter()
        for req in items:
            i = req["id"]
            codes = {req["choices"][name] for name in names}
            screen = {c for c in codes if req["short"][c]}
            passed = {
                c: {x for x in trials.CASES if outcomes[i, c][x]["admissible"]} for c in codes
            }
            full = {c for c in codes if len(passed[c]) == len(trials.CASES)}
            counts.update(
                requests=1,
                placements=len(codes),
                short_grid=int(req["solvable"]),
                short_any=int(bool(screen)),
                long_any=int(bool(full)),
                both_any=int(bool(screen and full)),
                same_proposal_both=int(bool(screen & full)),
                long_without_short_grid=int(bool(full and not req["solvable"])),
                short_placements=len(screen),
                long_placements=len(full),
                shared_placements=len(screen & full),
                **{case: int(any(case in p for p in passed.values())) for case in trials.CASES},
            )
            if "v1" in names:
                counts.update({f"selected_{k}": int(c in full) for k, c in choices[i].items()})
        return dict(counts)

    meshes = sorted({r["brief"]["mesh"] for r in requests})
    all_names = list(requests[0]["choices"])
    groups = {
        "selected": policies,
        "sft": [k for k in all_names if k.endswith(".sft")],
        "all": all_names,
    }
    return {
        k: dict(
            policies=names,
            overall=summarize(requests, names),
            by_mesh={
                m: summarize([r for r in requests if r["brief"]["mesh"] == m], names)
                for m in meshes
            },
        )
        for k, names in groups.items()
    }


def evaluate(folder):
    info, test = portfolio.recover(folder)
    source = folder / results.SUMMARY
    report = portfolio.panel.read(source)
    data, raw, outcomes = trials.recover(folder, report)
    if fingerprint(data) != info["forecasts"] or report["results"] != results.summary(
        data, raw, outcomes
    ):
        raise ValueError("Unverified cycle outcomes")
    portfolio.verify_inputs(test, data)
    spec = portfolio.settings()["test"]
    pool = {i: [q["votes"][k] for k in spec["policies"]] for i, q in test.items()}
    body = study(data, info["choices"], pool, outcomes, spec)
    if info["summary"]["placements"] != body["distinct_placements"]:
        raise ValueError("Different portfolio sizes")
    sources = dict(selection=digest(folder / portfolio.SEAL), trials=digest(source))
    pools = coverage(data["requests"], info["choices"], outcomes, spec["policies"])
    chk = pools["selected"]["overall"]
    if (
        chk["short_any"] != info["summary"]["short_robust_in_pool"]
        or chk["placements"] != body["distinct_placements"]
        or any(
            chk[f"selected_{key}"] != body["summary"][key]["all_passed"]
            for key in ["learned", *spec["controls"]]
        )
        or chk["long_any"] < body["summary"]["ceiling"]["all_passed"]
    ):
        raise ValueError("Inconsistent proposal coverage")
    return dict(**sources, **body), dict(**sources, pools=pools)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", type=Path, default=Path("reports"))
    args = p.parse_args()
    body, availability = evaluate(args.reports)
    portfolio.labels.write_once(args.reports / COVERAGE, availability)
    portfolio.labels.write_once(args.reports / OUTPUT, body)
    print(body["summary"]["learned"])
    for name, res in body["learned_minus"].items():
        print(name, res["overall"]["difference"], res["percentiles"])
