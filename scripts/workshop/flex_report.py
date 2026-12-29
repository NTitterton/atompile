"""Compare the two opposing arc loads with the committed Sectors selections.

The calculation uses only the published reports, never a running simulator.
It reports all attempts and separately the subset with resolved stiffness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from atompile import gear_states
from atompile import sector_results as players
from atompile import sectors as game
from atompile.fetch import digest

if __package__:
    from . import check_flex as audit
else:
    import check_flex as audit


lab = audit.lab
a = lab.a
score = lab.score


def draw(record, checks, arcs, fixture, limits):
    """Check the published state audit and return the two distinct secants."""
    if record["failure"] is not None:
        if (
            record["failure"] not in lab.FAILURES
            or record["measurement"] is not None
            or checks != dict(failure=record["failure"], partial=len(record["partial"]))
        ):
            raise ValueError("Inconsistent failed probe")
        return {str(j): dict(status="incomplete") for j in arcs}
    m = record["measurement"]
    if list(m["arcs"]) != list(map(str, arcs)) or set(checks) != {"zero", *map(str, arcs)}:
        raise ValueError("Changed arc set")
    zero = m["zero"]

    def endpoint(row, point, j):
        for name in ("delta_eV", "delta_eV_A"):
            if not score.real(point[name]) or not 0 <= point[name] <= 2e-6:
                raise ValueError("Changed engine measurement")
        source = fixture[str(j)]
        if (
            point["sites"] != m["count"]
            or point["loaded"] != source["rim"]
            or point["hub"] != source["hub"]
            or not score.real(point["residual_work_eV"])
        ):
            raise ValueError("Unexpected state audit")
        gear_states.close(row["shift"], point["shift"], 1e-12)
        work = row["nominal_pN_nm"] * point["shift"] / score.EV_TO_PN_NM
        gear_states.close(work, point["work_eV"], 1e-12)
        if row["nominal_pN_nm"]:
            drop = work - (row["energy_eV"] - zero["energy_eV"])
            gear_states.close(point["potential_drop_eV"], drop, 1e-12)

    endpoint(zero, checks["zero"], arcs[0])
    result = {}
    for j in arcs:
        key = str(j)
        q = m["arcs"][key]
        if q["load"] != fixture[key]:
            raise ValueError("Different loaded sites")
        for row, point in zip(q["rows"], checks[key], strict=True):
            endpoint(row, point, j)
        result[key] = score.stiffness([zero, *q["rows"]], limits)
    return result


def reconstruction(data, header, plan, cfg):
    if (
        data["version"] != "sector-flex-audit-1"
        or data["inputs"] != header
        or data["audit"] != digest(Path(audit.__file__))
    ):
        raise ValueError("Wrong free-rim audit")
    expected = {}
    responses = {}
    for q in plan["items"]:
        for arm in lab.panel.ARMS:
            uid = q["id"] + "." + arm
            rec = data["states"][uid]
            item = rec["record"]
            if (
                item["carbon_sha256"] != q["shapes"][arm]
                or item["arm"] != arm
                or item["id"] != q["id"]
                or item["pair_mDa"] != q["pair_mDa"]
            ):
                raise ValueError("Different shape")
            if item["measurement"] and item["measurement"]["count"] != sum(q["counts"][:2]):
                raise ValueError("Different atom count")
            responses[uid] = draw(item, rec["checks"], q["arcs"], plan["fixture"], cfg["limits"])
            expected[uid] = hashlib.sha256(audit.encode(item)).hexdigest()
    if set(data["states"]) != set(expected) or lab.label(expected) != data["measurements"]:
        raise ValueError("Unexpected loads")
    return responses


def comparisons(groups, responses, predictions):
    """All six edits. Preserve mixed outcomes, invalid probes and both arcs."""
    cases = {}
    for q in groups:
        key = q["id"]
        parent = responses[key + ".parent"]
        group = {}
        for i, arm in enumerate(game.LETTERS):
            edit = responses[key + "." + arm]
            group[arm] = {
                str(j): score.compare(parent[str(j)], edit[str(j)], float(predictions[key][i, j]))
                for j in q["arcs"]
            }
        cases[key] = group
    return cases


def evaluate(selected, cases):
    """Rows are training seeds or equiprobable letters. Columns are parents."""
    counts = Counter()
    hits = []
    spring = []
    choices = []
    for row in selected:
        if len(row) != len(cases) or any(v not in game.LETTERS or len(v) != 1 for v in row):
            raise ValueError("Expected one edit at each parent")
        choices.append("".join(row))
        for arm, variants in zip(row, cases.values(), strict=True):
            run = list(variants[arm].values())
            if len(run) != 2:
                raise ValueError("Need two opposite loads")
            counts.update(r["grade"] for r in run)
            hits.append(all(r["grade"] == "passed" for r in run))
            spring.append(all(r["spring_pass"] for r in run))
    if not counts or not set(counts) <= {"passed", "missed", "mixed", "unavailable"}:
        raise ValueError("No valid group of attempts")
    attempts = len(hits)
    return dict(
        letters=choices,
        attempts=attempts,
        arcs=2 * attempts,
        spring_both=sum(spring),
        passed_both=sum(hits),
        fraction_both=sum(hits) / attempts,
        grades=dict(sorted(counts.items())),
        pass_fraction=counts["passed"] / (2 * attempts),
    )


def deployment(cases, menus, decision):
    n = len(menus)
    order = {r["id"]: i for i, r in enumerate(menus)}
    if len(order) != n:
        raise ValueError("Duplicate menu")
    ix = [order[k] for k in cases]
    selected = {}
    for variant in game.MODES:
        actions, _ = players.check_models(decision[variant], variant, n)
        if variant == "ordered":
            actions.update(players.controls(decision["controls"], [game.observe(m) for m in menus]))
        policies = players.asks(actions, n)
        selected[variant] = {
            name: evaluate([[game.LETTERS[v[j]] for j in ix] for v in rows], cases)
            for name, rows in policies.items()
        }
    return selected


def report(args):
    cfg, plan, header = lab.conditions(args.specification, args.choices, args.springs)
    if digest(args.audit) != args.seal:
        raise ValueError("Use the repeated measurements")
    readings = json.loads(audit.regular(args.audit))
    responses = reconstruction(readings, header, plan, cfg)
    menus = a.menus("test")
    records = a.load("test", menus)
    predictions = {
        m["id"]: game.changes(a.validate(m, r)) for m, r in zip(menus, records, strict=True)
    }
    cases = comparisons(plan["items"], responses, predictions)
    flat = [t for q in cases.values() for edit in q.values() for t in edit.values()]
    players_report = deployment(cases, menus, json.loads(a.CHOICES.read_bytes()))
    aggregate = score.summary(flat)
    if (
        len(responses) != 42
        or len(flat) != 72
        or not math.isclose(
            players_report["ordered"]["random"]["pass_fraction"],
            sum(x["grade"] == "passed" for x in flat) / 72,
        )
    ):
        raise ValueError("Unexpected comparison count")
    status = Counter(x["status"] for item in responses.values() for x in item.values())
    return dict(
        version="sector-flex-grades-v1",
        inputs=header,
        audit=args.seal,
        grader=digest(Path(__file__)),
        policies=digest(Path(players.__file__)),
        status=dict(sorted(status.items())),
        summary=aggregate,
        players=players_report,
        comparisons=cases,
        responses=responses,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    audit.options(p)
    p.add_argument("--report", type=Path, default=lab.RESULTS)
    p.add_argument("--seal", required=True)
    args = p.parse_args()
    audit.output(args.report, args.record, report(args))


if __name__ == "__main__":
    main()
