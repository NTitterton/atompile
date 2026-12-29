"""Cross signed load recovery with the earlier two-sided stiffness observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import check_rim_release as check
else:
    import check_rim_release as check

audit, sim, r = check.audit, check.sim, check.recovery


def subset(entries, responses):
    by_amplitude = {str(load): [] for load in r.flex.LOADS[1:]}
    by_energy = {"large": [], "small": [], "negative": []}
    for uid, group in entries.items():
        if group is None:
            continue
        for key, record in group.items():
            j, signed = key.split(".")
            pair = responses[uid][j]["pairs"][str(abs(int(signed)))]
            by_amplitude[signed].append(record)
            label = "large" if abs(pair["energy_error"]) > 0.1 else "small"
            by_energy[label].append(record)
            if pair["energy_eV"] < 0:
                by_energy["negative"].append(record)
    return {k: r.totals(v) for k, v in {**by_amplitude, **by_energy}.items()}


def edits(mode, drawings, comparisons):
    grades = {}
    if mode == "direct":
        for base, arms in comparisons.items():
            for arm, pair in arms.items():
                grades[base + "." + arm] = [q["grade"] for q in pair.values()]
    elif mode == "restarted":
        for label, arc in comparisons.items():
            uid = label.rsplit(".", 1)[0] + ".A"
            grades.setdefault(uid, []).append(arc["restarted"]["grade"])
    if len(grades) != (36 if mode == "direct" else 6) or any(len(v) != 2 for v in grades.values()):
        raise ValueError("Wrong edit inventory")
    accepted = [k for k, v in grades.items() if all(x == "passed" for x in v)]
    return dict(
        attempts=len(grades),
        both_arcs=accepted,
        with_edit=[k for k in accepted if drawings[k] and drawings[k][1]],
        with_parent_and_edit=[
            k
            for k in accepted
            if all(drawings[z] and drawings[z][1] for z in (k, k.rsplit(".", 1)[0] + ".parent"))
        ],
    )


def summary(mode, states, limits):
    inp, res = sim.lookup(mode)
    items = {}
    for uid, entry in inp["states"].items():
        key = mode + "." + uid
        old = r.access(entry["record"], mode)
        if old is None:
            if key in states:
                raise ValueError("Cannot restore a missing drawing")
            items[uid] = None
            continue
        rec = states[key]
        if set(rec) != set(old[1]):
            raise ValueError("Wrong release labels")
        items[uid] = {k: r.decision(v, limits) for k, v in rec.items()}
    full = r.aggregate(items)
    flat = [v for row in items.values() if row is not None for v in row.values()]
    if len(flat) != (320 if mode == "direct" else 96):
        raise ValueError("Incomplete series")
    return dict(
        **full,
        signs=r.totals(flat),
        subsets=subset(items, res["responses"]),
        edits=edits(mode, full["drawings"], res["comparisons"]),
        results=items,
    )


def verified(plan_pin, audit_pin):
    sim.fixed()
    if sim.digest(sim.PLAN) != plan_pin or sim.digest(sim.CHECKED) != audit_pin:
        raise ValueError("Different study or state hashes")
    report = json.loads(audit.regular(sim.CHECKED))
    plan = json.loads(audit.regular(sim.PLAN))
    if (
        plan["specification"] != sim.PIN
        or plan["analysis"] != sim.digest(Path(r.__file__))
        or plan["source"] != sim.digest(Path(sim.__file__))
        or report["study"] != sim.PIN
        or report["plan"] != plan_pin
        or report["checker"] != sim.digest(Path(check.__file__))
        or set(report["states"])
        != {u for u, row in plan["records"].items() if "failure" not in row}
    ):
        raise ValueError("Different study")
    cfg = json.loads(audit.regular(sim.lab.panel.SPEC))
    if sim.digest(sim.lab.panel.SPEC) != sim.lookup("direct")[0]["inputs"]["specification"]:
        raise ValueError("Different acceptance thresholds")
    return dict(
        version="rim-recovery-1",
        study=sim.PIN,
        plan=plan_pin,
        audit=audit_pin,
        grader=sim.digest(Path(__file__)),
        outcomes={m: summary(m, report["states"], cfg["limits"]) for m in r.PATHS},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", required=True)
    p.add_argument("--plan", required=True)
    op = p.add_mutually_exclusive_group(required=True)
    op.add_argument("--record", action="store_true")
    op.add_argument("--verify", action="store_true")
    args = p.parse_args()
    audit.output(sim.RESULT, args.record, verified(args.plan, args.audit))


if __name__ == "__main__":
    main()
