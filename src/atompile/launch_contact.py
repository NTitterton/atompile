"""Separate the first fresh drawing and the familiar uniform gear under direct forces."""

from __future__ import annotations

import numpy as np

from . import launch_refinement as fine
from . import motion_trials as motion

old = motion.old
s = fine.s


def targets(cases):
    if len(cases) != fine.EXAMPLE + 1:
        raise ValueError("Need the submitted drafts including the uniform gear")
    selected = [cases[j] for j in fine.CONTACT]
    validate(selected)
    return selected


def validate(selected):
    if [q["draft"] for q in selected] != [
        fine.FIRST,
        fine.REFERENCE,
    ] or motion.REFERENCE != fine.REFERENCE:
        raise ValueError("Keep the first test and the example separate, in the filed order")
    for case in selected:
        legal = fine.g.edits(case["draft"])[1:]
        if set(case) != {"draft", *fine.METHODS} or any(case[k] not in legal for k in fine.METHODS):
            raise ValueError("Expected two single-tooth proposals")
    if set(selected[0].values()) & set(selected[1].values()):
        raise ValueError("Overlapping tests")


def split(cases, control, nominees):
    validate(cases)
    requested = set(fine.unique(cases))
    base, prior = map(set, (control, nominees))
    if (
        base & prior
        or fine.FIRST in base | prior
        or fine.REFERENCE not in base
        or set(cases[0].values()) & (base | prior)
    ):
        raise ValueError("Unfamiliar control or previously observed test")
    return dict(
        control=sorted(requested & base),
        nominees=sorted(requested & prior),
        fresh=sorted(requested - base - prior),
    )


def panel_masks(measured):
    def bits(panel):
        if set(panel) != {motion.pilot.start(i) for i in range(s.N)}:
            raise ValueError("Incomplete start list")
        return s.mask(np.asarray([panel[motion.pilot.start(i)]["ok"] for i in range(s.N)]))

    masks = {step: {w: bits(row[step]) for w, row in measured.items()} for step in old.PANELS}
    for w, row in measured.items():
        if s.mask(motion.matched(row)) != masks["5fs"][w] & masks["1.25fs"][w]:
            raise ValueError("Inconsistent start numbering")
    return masks


def estimates(measured, forecast):
    if set(forecast) != set(measured):
        raise ValueError("Expected a fine estimate for every direct run")
    out = {}
    for word in measured:
        columns = [measured[word][step] for step in old.PANELS]
        actual = [s.flags(v) for v in columns]
        guess = [s.flags(v.passed) for v in forecast[word]]
        if len(guess) != 2:
            raise ValueError("Both estimates required")
        expected = actual + [actual[0] & actual[1]]
        predicted = guess + [guess[0] & guess[1]]
        out[word] = {
            p: motion.pilot.confusion(x, y)
            for p, x, y in zip(fine.PHASES, expected, predicted, strict=True)
        }
    return out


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
        raise ValueError("Need exactly the requested drawings and steps")
    actual = panel_masks(tables)
    rows, counts = fine.paired(cases, actual)
    if rows["both"][1]["initial"] != 111:
        raise ValueError("Different uniform control")
    lookup = {w: {p: actual[p][w] for p in old.PANELS} for w in names}
    confusion = estimates(lookup, forecast)
    estimated = {
        step: {w: pair[i].passed for w, pair in forecast.items()}
        for i, step in enumerate(old.PANELS)
    }
    expected, _ = fine.paired(cases, estimated)
    trials = {}
    for i, (key, case) in enumerate(zip(("first", "example"), cases, strict=True)):
        trials[key] = dict(
            request=case,
            observed={p: v[i] for p, v in rows.items()},
            forecast={p: v[i] for p, v in expected.items()},
            performance=compare(case, tables, rows["both"][i]),
        )
    by_motor = {
        w: {m: old.describe(old.service(tables[w], m)) for m in motion.MOTORS} for w in names
    }
    return dict(trials=trials, starts=counts, estimate_errors=confusion, performance=by_motor)
