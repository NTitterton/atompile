"""Read the 4:1 development game without CAD, a model, or the integration kernels."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import reducer_match as match
import reducer_policy as policy
import reducer_report as report

from atompile.fetch import digest


def records(cfg, phase, menu, rows):
    """Recreate design inputs and rewards in scheduled order from a flat table."""
    if phase not in ("development", "validation"):
        raise ValueError("Cannot optimize against the test measurements")
    tasks = match.schedule(cfg, phase, menu)
    seen = set()
    runs = []
    for task, r in zip(tasks, rows, strict=True):
        setting, i, t = task
        m = match.drive.schedule_record(task)
        key = match.signed(task)
        layout = [
            float(r[k])
            for k in (
                "nominal_span_angstrom",
                "nominal_axial_angstrom",
                "stagger_teeth",
                "stiffness_n_m",
                "damping_ratio",
                "gain",
            )
        ]
        if (
            r["stage"] != phase
            or key in seen
            or r["task_sha256"] != key
            or int(r["index"]) != i
            or t.condition != r["condition"]
            or float(r["load_pn_nm"]) != t.request().loads[0]
            or float(r["dt_ps"]) != t.dt
            or layout != [t.design.span, t.design.axial, t.design.stagger, *setting]
            or r["admissible"] not in ("True", "False")
        ):
            raise ValueError("Wrong drive or installation in table")
        admissible = r["admissible"] == "True"
        if admissible != (r["failures"] == "") or (admissible and r["status"] != "completed"):
            raise ValueError("Invalid acceptance flag")
        reward = float(r["delivery_with_failures"])
        if admissible:
            cost = float(r["positive_work_ev"]) + max(0.0, -float(r["delta_energy_ev"]))
            if (
                cost <= 1e-10
                or not math.isclose(
                    float(r["load_work_ev"]) / cost, reward, abs_tol=1e-13, rel_tol=0
                )
                or reward != float(r["delivery_fraction"])
                or not 0 <= reward <= 1.01000001
            ):
                raise ValueError("Invalid delivery")
        elif reward != 0:
            raise ValueError("Failed trial scored nonzero")
        runs.append(dict(**m, run=dict(admissible=admissible, delivery_fraction=reward)))
        seen.add(key)
    return dict(rows=runs)


def inputs(folder, phase="development", shortlist=None):
    cfg = match.setup()
    meta = match.read(folder / report.REPORT)
    path = folder / report.READINGS
    if meta["protocol"] != digest(match.PLAN) or digest(path) != meta["sha256"]:
        raise ValueError("Different study or trial export")
    if phase == "development":
        if shortlist is not None:
            raise ValueError("Development requires the complete action space")
        menu = list(match.policies(cfg, "fixed"))
    elif phase == "validation" and shortlist == meta["shortlist"]["choices"]:
        menu = sorted({tuple(p) for arm in match.ARMS for p in shortlist[arm]})
    else:
        raise ValueError("Use only the development game or its frozen shortlist")
    with path.open(newline="") as stream:
        rows = (r for r in csv.DictReader(stream) if r["stage"] == phase)
        data = records(cfg, phase, menu, rows)
    return cfg, meta, data


def game(arm="scheduled", folder=Path("reports")):
    """Return ordered designer actions, installation triples and their zero-sum payoffs."""
    cfg, _, data = inputs(folder)
    menu = list(match.policies(cfg, arm))
    table = policy.build_table(cfg, "development", data, menu)
    return menu, policy.TRIPLES, policy.payoffs(table)


def replay(folder):
    cfg, meta, data = inputs(folder)
    choices = {}
    for arm in match.ARMS:
        menu = list(match.policies(cfg, arm))
        table = policy.build_table(cfg, "development", data, menu)
        choices[arm], stats = policy.solve(cfg["training"], menu, table)
        if choices[arm] != meta["shortlist"]["choices"][arm] or not report.same(
            stats, meta["shortlist"]["detail"][arm]
        ):
            raise ValueError("Cannot reproduce self-play")
        print(arm, len(menu), "policies", stats["exact"], "LP", stats["curve"][-1]["gap"], "gap")
    if "selection" not in meta:
        return
    _, _, validation = inputs(folder, "validation", choices)
    for arm, items in choices.items():
        menu = list(map(tuple, items))
        table = policy.build_table(cfg, "validation", validation, menu)
        winner, detail = policy.compare(menu, table)
        if winner != meta["selection"]["choices"][arm] or not report.same(
            detail, meta["selection"]["detail"][arm]
        ):
            raise ValueError("Cannot reproduce finalist")
        print(arm, winner[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("reports"))
    replay(p.parse_args().folder)
