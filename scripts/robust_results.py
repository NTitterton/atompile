"""Regrade complete engagement cycles, compare matched proposals and audit numerical changes."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import robust_turns as rt

from atompile.fetch import atomic_json
from atompile.snapshot import Snapshot
from nanollm.gears.tournament import fingerprint
from nanollm.synthesis.outcomes import work

ARMS = ("robust_target", "nominal_target")
PHASES = ("short", "primary", "refined")
EXAMPLE = "c437ff99a892a87d6b3e78ee833af2e0495781d3736b7d99e4933219645d871c"


@dataclass
class Graded:
    cfg: dict
    plan: dict
    trials: dict
    rows: dict
    calibration: dict


def audit_plan(folder, cfg, requests, jobs, phases):
    plan = json.loads((folder / "plan.json").read_bytes())
    meta = rt.context(cfg)
    # The reference machine can verify traces from another supported build.
    build = plan["compiled"]
    if set(build) != set(meta["compiled"]) or any(not build[k] for k in build):
        raise ValueError("Incomplete simulator identity")
    meta["compiled"] = build
    expected = dict(
        **meta,
        context=fingerprint(meta),
        counts=dict(Counter(phases.values())),
        requests=len(requests),
        cases=fingerprint(sorted(k.token for k in jobs)),
    )
    if plan != expected or folder.name != plan["context"]:
        raise ValueError("Mismatched code, build or simulation inputs")
    return plan


def calibration(source, requests):
    saved = {}
    cols = [
        "task",
        "id",
        "prompt",
        "nominal_column",
        "conditions",
        "values",
        "legal_codes",
        "details",
    ]
    for batch in source.batches("grids", "train", columns=cols):
        for r in batch.to_pylist():
            i = r["id"]
            if i not in requests:
                continue
            if i in saved or r["task"] != "drive" or r["conditions"] != 36:
                raise ValueError("Mismatched calibration set")
            targets = requests[i]["solutions"]
            matrix = np.asarray(r["values"]).reshape(-1, r["conditions"])
            values = {
                arm: float(matrix[r["legal_codes"].index(v["code"]), r["nominal_column"]])
                for arm, v in targets.items()
            }
            saved[i] = dict(prompt=r["prompt"], details=r["details"], values=values)
    if saved.keys() != requests.keys():
        raise ValueError("Incomplete references")
    return saved


def grade(requests, grids, raw, saved, selected):
    rows = {}
    errors = {arm: 0.0 for arm in ARMS}
    for i, request in requests.items():
        brief = request["brief"]
        solutions = request["solutions"]
        if set(solutions) != set(ARMS) or asdict(brief) != json.loads(saved[i]["details"]):
            raise ValueError("Changed request")
        actions = {arm: entry["code"] for arm, entry in solutions.items()}
        passes = {arm: entry["passed"] for arm, entry in solutions.items()}
        tests = {}
        for arm, solution in solutions.items():
            for phase in selected:
                for case, key in solution["by_phase"][phase].items():
                    r = rt.regrade(raw[key], key, brief, grids[brief.mesh].mesh)
                    tests[arm, phase, case] = dict(**r, token=key.token)
                    if phase == "short":
                        error = abs(r["utility"] - saved[i]["values"][arm])
                        if error > 1e-6 or not r["admissible"] or case != "nominal":
                            raise ValueError("Inconsistent nominal replay")
                        errors[arm] = max(errors[arm], error)
        rows[i] = dict(
            brief=brief,
            actions=actions,
            passes=passes,
            strict=passes[ARMS[1]] < 36,
            same=len(set(actions.values())) == 1,
            trials=tests,
        )
    return rows, errors


def collect(folder, cfg, inputs, saved, *, phases=PHASES):
    grids, requests, tasks, first = inputs
    if (
        tuple(cfg["contrast"]) != ARMS
        or not phases
        or tuple(phases) != PHASES[: len(phases)]
        or len(phases) > len(PHASES)
    ):
        raise ValueError("Use the locked labels and a consecutive sequence of checks")
    plan = audit_plan(folder, cfg, requests, tasks, first)
    raw = {}
    for key, brief in tasks.items():
        if first[key] in phases:
            raw[key] = rt.record(folder, plan["context"], key, brief, grids[key.mesh].mesh)
    if len(raw) != sum(plan["counts"][k] for k in phases):
        raise ValueError("Incomplete simulation readback")
    rows, errors = grade(requests, grids, raw, saved, phases)
    stamp = dict(
        distinct=plan["counts"]["short"], decisions=2 * len(rows), maximum_utility_error=errors
    )
    return Graded(cfg, plan, raw, rows, stamp)


def reasons(record, limit):
    if record["status"] != "completed":
        return [record["status"]]
    failure = []
    if not record["accurate"]:
        failure.append("balance")
    if record["min_r_over_sigma"] is None or record["min_r_over_sigma"] < 0.68:
        failure.append("clearance")
    if record["peak_reaction_nn"] is None or record["peak_reaction_nn"] > limit:
        failure.append("support")
    if record["ratio_fraction"] is None or abs(1.0 - record["ratio_fraction"]) > 0.05:
        failure.append("ratio")
    if record["peak_phase_teeth"] is None or record["peak_phase_teeth"] > 0.30:
        failure.append("phase")
    if bool(failure) == record["admissible"]:
        raise ValueError("Gates and verdict disagree")
    return failure


def delivery(row):
    return row["delivery_fraction"] if row["admissible"] else 0.0


def average(items):
    return math.fsum(items) / len(items) if items else None


def comparison(left, right):
    """Measure the difference per condition. An inadmissible action always delivers zero."""
    if not left or len(left) != len(right):
        raise ValueError("Missing or incomplete comparison")
    a = work(left)
    b = work(right)
    both = []
    gains = losses = 0
    delta = []
    for x, y in zip(left, right, strict=True):
        wins = x["admissible"] and not y["admissible"]
        gain = delivery(x) - delivery(y)
        delta.append(gain)
        if x["admissible"] and y["admissible"]:
            both.append((x["delivery_fraction"], y["delivery_fraction"]))
        elif wins:
            gains += 1
        elif y["admissible"]:
            losses += 1
    if (
        gains + len(both) != a["passed"]
        or losses + len(both) != b["passed"]
        or not math.isclose(
            average(delta), a["unconditional_delivery"] - b["unconditional_delivery"], abs_tol=1e-12
        )
    ):
        raise ValueError("Pairing failed")
    return dict(
        attempts=len(left),
        robust=a,
        nominal=b,
        difference=average(delta),
        gained=gains,
        lost=losses,
        both=len(both),
        neither=len(left) - gains - losses - len(both),
        common_robust=average([x for x, y in both]),
        common_nominal=average([y for x, y in both]),
        common_difference=average([x - y for x, y in both]),
    )


def group(entries, phase, cases):
    def side(arm):
        return [[r["trials"][arm, phase, k] for k in cases] for r in entries]

    a, b = map(side, ARMS)
    diff = []
    full = Counter(robust=0, nominal=0, both=0, gained=0, lost=0)
    for left, right in zip(a, b, strict=True):
        x, y = [all(z["admissible"] for z in v) for v in (left, right)]
        full.update(
            robust=int(x),
            nominal=int(y),
            both=int(x and y),
            gained=int(x and not y),
            lost=int(y and not x),
        )
        diff.append(average([delivery(u) - delivery(v) for u, v in zip(left, right, strict=True)]))

    def compact(values):
        return [r for items in values for r in items]

    overall = comparison(compact(a), compact(b))
    components = {k: comparison([r[j] for r in a], [r[j] for r in b]) for j, k in enumerate(cases)}
    if not math.isclose(average(diff), overall["difference"], abs_tol=1e-12):
        raise ValueError("Unequal condition coverage")
    limits = [entry["brief"].support for entry in entries]
    failures = {}
    for arm, table in zip(ARMS, (a, b), strict=True):
        tally = Counter()
        for limit, records in zip(limits, table, strict=True):
            for row in records:
                tally.update(reasons(row, limit))
        failures[arm] = dict(tally)
    return dict(
        requests=len(entries),
        pass_every=dict(full),
        overall=overall,
        cases=components,
        request_wins=sum(v > 0 for v in diff),
        request_ties=sum(v == 0 for v in diff),
        request_losses=sum(v < 0 for v in diff),
        reasons=failures,
    )


def assess(panel, phase):
    cases = list(panel.cfg["cases"])
    rows = list(panel.rows.values())
    meshes = sorted({r["brief"].mesh for r in rows})
    return dict(
        all=group(rows, phase, cases),
        strict=group([r for r in rows if r["strict"]], phase, cases),
        meshes={k: group([r for r in rows if r["brief"].mesh == k], phase, cases) for k in meshes},
    )


def sensitivity(left, right, a, b):
    if left.cfg != right.cfg or left.rows.keys() != right.rows.keys():
        raise ValueError("Unmatched sensitivity panels")
    cases = list(left.cfg["cases"])
    results = {}
    for arm in ARMS:

        def matches(key, arm=arm):
            return [
                (row["trials"][arm, a, k], right.rows[i]["trials"][arm, b, k])
                for i, row in left.rows.items()
                for k in cases
                if key is None or k == key
            ]

        def check(pairs):
            difference = [delivery(y) - delivery(x) for x, y in pairs]
            return dict(
                outcomes=len(pairs),
                changed=sum(x["admissible"] != y["admissible"] for x, y in pairs),
                different_state=sum(x["status"] != y["status"] for x, y in pairs),
                mean_delivery_change=average(difference),
                mean_abs_change=average(list(map(abs, difference))),
                largest_change=max(map(abs, difference)),
            )

        results[arm] = dict(
            overall=check(matches(None)), cases={k: check(matches(k)) for k in cases}
        )
    matched = {}
    for i, row in left.rows.items():
        for arm in ARMS:
            for k in cases:
                x = row["trials"][arm, a, k]
                y = right.rows[i]["trials"][arm, b, k]
                if a == b and x["token"] != y["token"]:
                    raise ValueError("A request changed between hosts")
                value = (y["token"], x["status"], y["status"])
                if matched.setdefault(x["token"], value) != value:
                    raise ValueError("Inconsistent raw matching")
    if (
        len({x[0] for x in matched.values()}) != len(matched)
        or len(matched) != left.plan["counts"][a]
    ):
        raise ValueError("Motions were not matched one to one")
    return dict(
        initial=left.plan["context"],
        repeat=right.plan["context"],
        phase=[a, b],
        distinct=len(matched),
        state_changes=sum(x != y for t, x, y in matched.values()),
        grades=results,
    )


def examples(panel, phases):
    e = panel.rows[EXAMPLE]
    return dict(
        id=EXAMPLE,
        brief=asdict(e["brief"]),
        choices=e["actions"],
        short_counts=e["passes"],
        rows=[
            dict(
                arm=arm,
                phase=phase,
                condition=k,
                token=row["token"],
                status=row["status"],
                peak_nn=row.get("peak_reaction_nn"),
                fraction=row.get("delivery_fraction"),
                passed=row["admissible"],
                failed=reasons(row, e["brief"].support),
            )
            for (arm, phase, k), row in e["trials"].items()
            if phase in phases
        ],
    )


def physical(panel):
    by_key = {k.token: v for k, v in panel.trials.items()}
    if len(by_key) != len(panel.trials):
        raise ValueError("Different trajectories have the same ID")
    return dict(
        trajectories=len(by_key),
        sha256=fingerprint(by_key),
        steps=sum(v["steps"] for v in by_key.values()),
        states=dict(Counter(v["status"] for v in by_key.values())),
        outcomes=sum(len(r["trials"]) for r in panel.rows.values()),
    )


def summary(panel, phases):
    result = dict(
        plan=panel.plan,
        physical=physical(panel),
        calibration=panel.calibration,
        strict=sum(r["strict"] for r in panel.rows.values()),
        identical=sum(r["same"] for r in panel.rows.values()),
        example=examples(panel, phases),
    )
    for phase in phases:
        if phase != "short":
            result[phase] = assess(panel, phase)
    if "refined" in phases:
        result["time_step"] = sensitivity(panel, panel, "primary", "refined")
    return result


def run(a):
    cfg = json.loads(rt.CFG.read_bytes())
    labels = Snapshot(a.labels, sha256=cfg["source"])
    inputs = rt.study(a.machines, a.labels, cfg)
    saved = calibration(labels, inputs[1])
    phases = PHASES[: PHASES.index(a.through) + 1]
    left = collect(a.folder, cfg, inputs, saved, phases=phases)
    result = summary(left, phases)
    print("Verified", result["physical"], result["calibration"], flush=True)
    if a.other:
        right = collect(a.other, cfg, inputs, saved, phases=phases)
        if left.plan["compiled"] == right.plan["compiled"]:
            raise ValueError("Expected different simulator builds")
        result["replica"] = summary(right, phases)
        result["platform"] = {
            phase: sensitivity(left, right, phase, phase) for phase in phases if phase != "short"
        }
    if a.package:
        if phases != PHASES or a.other:
            raise ValueError("Package a complete single-host panel")
        from robust_package import publish

        result["package"] = publish(left, saved, labels, a.package, result)
    atomic_json(a.out, result)
    for phase in phases[1:]:
        row = result[phase]["all"]
        print(phase, row["overall"]["difference"], row["pass_every"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--other", type=Path)
    p.add_argument("--through", choices=PHASES, default="refined")
    p.add_argument("--machines", type=Path, default=Path("artifacts/snapshots/v1/machines"))
    p.add_argument("--labels", type=Path, default=Path("artifacts/experiments/robust"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--package", type=Path)
    a = p.parse_args()
    if any(
        o.resolve().is_relative_to(root.resolve())
        for o in (a.out, a.package)
        if o
        for root in (a.folder, a.labels, a.machines, a.other)
        if root
    ):
        p.error("Choose a separate output location")
    if a.package and a.out.resolve().is_relative_to(a.package.resolve()):
        p.error("Keep the receipt outside the package")
    run(a)
