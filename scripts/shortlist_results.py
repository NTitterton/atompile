"""Evaluate a fixed five-placement search and reconstruct it from portable records."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import cycle_results as metrics
import cycle_trials as trials
import numpy as np
import shortlist as study

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

RESULT = "shortlist-results.json"
READINGS = "shortlist-motions.csv.gz"
GRADES = "shortlist-grades.csv.gz"
CASES = trials.CASES


def select(req, outcomes, spec):
    """Choose one action per request even for the two unattainable hindsight bounds."""
    c = req["choices"]
    arms = {f"{p}.{k}": c[f"{p}.{k}"] for p in spec["pools"] for k in spec["rules"]}

    def delivered(code):
        results = outcomes[req["id"], code]
        return math.fsum(results[k]["delivery"] for k in CASES)

    for pool in ["v1", "uniform"]:
        group = [c[f"{pool}.rank{i}"] for i in range(1, 1 + spec["width"])]
        if len(set(group)) != spec["width"] or not {
            arms[f"{pool}.{k}"] for k in spec["rules"]
        } <= set(group):
            raise ValueError("Control selected a design outside its five proposals")
        arms[pool + ".first"] = group[0]
        arms[pool + ".ceiling"] = max(group, key=delivered)
    return arms


def results(data, outcomes):
    requests = data["requests"]
    spec = data["settings"]["test"]
    n = len(requests)
    selected = [select(req, outcomes, spec) for req in requests]
    names = list(selected[0])
    finer = [i for i, r in enumerate(requests) if r["slot"] == 0]
    if len(finer) != spec["cells"] or len(names) != 13:
        raise ValueError("Expected 13 policies and one finer repeat per cell")
    raw = {
        k: [outcomes[r["id"], row[k]] for r, row in zip(requests, selected, strict=True)]
        for k in names
    }
    series = {k: [[r[t] for t in CASES] for r in rows] for k, rows in raw.items()}
    cells = metrics.groups(data)
    rng = np.random.default_rng(spec["seed"])
    draws = np.concatenate(
        [rng.choice(idx, (spec["draws"], len(idx))) for _, idx in sorted(cells.items())], axis=1
    )
    if draws.shape != (spec["draws"], n):
        raise ValueError("Unbalanced draws")

    def compare(left, right):
        a, b = series[left], series[right]
        x = np.asarray(metrics.by_request(a, b))
        if x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError("Unbalanced panel")

        def subset(indices, cases):
            def sliced(m):
                return [[m[i][j] for j in cases] for i in indices]

            return metrics.contrast(sliced(a), sliced(b))

        interval = np.percentile(x[draws].mean(axis=1), spec["percentiles"])
        meshes = [r["brief"]["mesh"] for r in requests]
        return dict(
            left=left,
            right=right,
            same_choice=sum(t[left] == t[right] for t in selected),
            overall=metrics.contrast(a, b),
            percentiles=interval.tolist(),
            by_gear={
                m: subset([i for i, key in enumerate(meshes) if key == m], range(4))
                for m in sorted(set(meshes))
            },
            by_condition={k: subset(range(n), [j]) for j, k in enumerate(CASES)},
        )

    summary = {}
    for name, rows in series.items():

        def repeat(case, key=name):
            return [[raw[key][i][case]] for i in finer]

        pool, method = name.split(".")
        if (
            method != "ceiling"
            and pool != "all"
            and max(metrics.by_request(rows, series[pool + ".ceiling"])) > 1e-14
        ):
            raise ValueError("Selection beats best available proposal")
        budget = (
            None
            if method == "ceiling"
            else 0
            if method == "first"
            else 36 * (spec["menu"] if pool == "all" else spec["width"])
        )
        summary[name] = dict(
            short_per_request=budget,
            overall=metrics.block(rows),
            fine_minus_primary=metrics.contrast(repeat(trials.FINE), repeat(CASES[0])),
            changed=sum(
                raw[name][i][trials.FINE]["admissible"] != raw[name][i][CASES[0]]["admissible"]
                for i in finer
            ),
        )
    return dict(
        n=n,
        choices=fingerprint(selected),
        summary=summary,
        primary=compare("v1.learned", "v1.league"),
        secondary=[compare(left, right) for left, right in spec["secondary"]],
    )


def grade_rows(data, outcomes):
    """Preserve losing candidates, collisions and unseated mounts. Retain join keys."""
    for r in data["requests"]:
        names = select(r, outcomes, data["settings"]["test"])
        for code in sorted(set(r["choices"].values())):
            for case, t in outcomes[r["id"], code].items():
                yield dict(
                    id=r["id"],
                    slot=r["slot"],
                    mesh=r["brief"]["mesh"],
                    code=code,
                    roles=" ".join(sorted(k for k, c in r["choices"].items() if c == code)),
                    selected=" ".join(sorted(k for k, c in names.items() if c == code)),
                    condition=case,
                    token=t["token"],
                    status=t["status"],
                    accurate=t["accurate"],
                    admissible=t["admissible"],
                    failures=" ".join(sorted(t["failed"])),
                    credited_delivery=t["delivery"],
                )


def analyze(folder, source=None):
    data = study.recover(folder)
    grids = trials.virtual_grids()
    jobs, assignments = study.schedule(data, grids)
    previous = study.panel.read(folder / RESULT) if source is None else None
    plan = previous["plan"] if previous else study.panel.read(source / "plan.json")
    if plan != study.identify(data, jobs, plan["compiled"]) or (
        source and source.name != plan["context"]
    ):
        raise ValueError("Schedule changed")
    if source:
        raw = {
            k: study.rt.record(source, plan["context"], k, b, grids[k.mesh].mesh)
            for k, b in jobs.items()
        }
    else:
        raw = trials.decode_readings(
            trials.read(folder / READINGS, previous["files"][READINGS]), jobs
        )
    outcomes = trials.grade(data, grids, assignments, raw)
    readings = trials.csv_text(trials.encode_readings(raw))
    grades = trials.csv_text(grade_rows(data, outcomes))
    files = {}
    for path, text in [(READINGS, readings), (GRADES, grades)]:
        if source:
            files[path] = trials.save(folder / path, text)
        else:
            files[path] = previous["files"][path]
            if text != trials.read(folder / path, files[path]):
                raise ValueError("Different portable records")
    report = dict(
        plan=plan,
        inputs=digest(folder / study.SEAL),
        files=files,
        results=results(data, outcomes),
        placements=len(assignments),
        measurements=len(raw),
        grades=sum(map(len, outcomes.values())),
        status=dict(Counter(r["status"] for r in raw.values())),
        steps=sum(r["steps"] for r in raw.values()),
    )
    if source:
        study.panel.source.write_once(folder / RESULT, report)
    elif previous != report:
        raise ValueError("Failed to reproduce search experiment")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folder", type=Path, nargs="?", help="Raw results directory. Omit to replay the tables."
    )
    p.add_argument("--reports", type=Path, default=Path("reports"))
    a = p.parse_args()
    if a.folder and a.reports.resolve().is_relative_to(a.folder.resolve()):
        p.error("Store summary separately from raw results")
    out = analyze(a.reports, a.folder)
    primary = out["results"]["primary"]
    print(out["measurements"], out["grades"], out["steps"])
    print(primary["overall"]["difference"], primary["percentiles"])
