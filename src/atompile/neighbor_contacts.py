"""Keep the four prespecified direct comparisons separate from the large screening panel."""

from __future__ import annotations

from . import launch_contact as prior
from . import neighbor_steps as fine

motion, old, s = prior.motion, prior.old, prior.s
panel_masks = prior.panel_masks
estimates = prior.estimates


def validate(selected):
    if len(selected) != fine.DIRECT:
        raise ValueError("Expected just four drawings in admission order")
    seen = set()
    for row in selected:
        if set(row) != {"draft", *fine.METHODS}:
            raise ValueError("Different proposal set")
        variants = fine.g.edits(row["draft"])[1:]
        if any(row[k] not in variants for k in fine.METHODS):
            raise ValueError("Expected one-tooth proposals")
        if seen.intersection(row.values()):
            raise ValueError("Repeated drawing across requests")
        seen.update(row.values())


def targets(cases, order):
    if len(cases) != fine.assessment.N or [r["draft"] for r in cases] != order:
        raise ValueError("Unexpected draft sequence")
    selected = cases[: fine.DIRECT]
    validate(selected)
    return selected


def compare(case, tables, observations):
    result = {}
    for kind in fine.METHODS:
        reference, candidate = [tables[case[k]] for k in ("draft", kind)]
        detail = {
            k: old.compare(old.service(reference, k), old.service(candidate, k))
            for k in motion.MOTORS
        }
        stats = observations["methods"][kind]
        full = detail["both"]
        if (
            full["change"] != stats["change"]
            or full["passed_reference"] != stats["initial"]
            or full["passed_candidate"] != stats["proposal"]
            or len(full["lost"]) != stats["lost"]
            or len(full["gained"]) != stats["added"]
            or any(detail[m]["change"] != stats[m] for m in ("speed", "torque"))
        ):
            raise ValueError("Mismatched start or motor grouping")
        result[kind] = detail
    return result


def report(cases, tables, forecast):
    validate(cases)
    names = fine.unique(cases)
    if sorted(tables) != names or tuple(fine.PHASES[:2]) != tuple(old.PANELS):
        raise ValueError("Need each specified drawing at both steps")
    actual = panel_masks(tables)
    rows, counts = fine.paired(cases, actual)
    lookup = {w: {p: actual[p][w] for p in old.PANELS} for w in names}
    confusion = estimates(lookup, forecast)
    estimated = {
        step: {w: pair[i].passed for w, pair in forecast.items()}
        for i, step in enumerate(old.PANELS)
    }
    expected, _ = fine.paired(cases, estimated)
    trials = []
    for i, case in enumerate(cases):
        trials.append(
            dict(
                index=i,
                request=case,
                observed={p: v[i] for p, v in rows.items()},
                forecast={p: v[i] for p, v in expected.items()},
                performance=compare(case, tables, rows["both"][i]),
            )
        )
    by_motor = {
        w: {k: old.describe(old.service(tables[w], k)) for k in motion.MOTORS} for w in names
    }
    return dict(
        trials=trials,
        starts=counts,
        estimate_errors=confusion,
        performance=by_motor,
        shifts={k: fine.shifts(expected["both"], rows["both"], k) for k in fine.METHODS},
        results={p: fine.describe(v) for p, v in rows.items()},
    )
