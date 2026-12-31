"""Grade the frozen offset diagnostic using the same hindsight edit as AtomBench.

The earlier diagnostic source is itself an input to the next experiment.
Keep its proposals and its first-maximum audit byte-for-byte reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import repair_centering as c
from .fetch import digest

g, grade = c.game, c.grade


def hindsight(initial, options):
    rows = []
    differing = 0
    signed = 0
    for (before,), variants in zip(initial, options, strict=True):
        if len(variants) != g.ACTIONS:
            raise ValueError("Expected all alternative launches")
        best = g.teacher([before, *variants])
        edits = [
            dict(grade.reference.compare(before.passed, row.passed), action=i)
            for i, row in enumerate(variants)
        ]
        first = max(range(len(edits)), key=lambda i: edits[i]["gain"])
        if edits[best]["gain"] != edits[first]["gain"]:
            raise ValueError("Changed hindsight ceiling")
        differing += int(first != best)
        signed += int(edits[best]["change"] != edits[first]["change"])
        rows.append(dict(methods=dict(best=edits[best], first=edits[first])))
    return grade.reference.totals(rows, ["best"]), dict(
        different_actions=differing,
        different_signed_gains=signed,
        first_maximum=grade.reference.totals(rows, ["first"]),
    )


def grade_choices(plan, allowed, initial, options, answers):
    result = c.evaluate(plan, allowed, initial, options)
    totals = result["methods"]
    baseline, info = hindsight(initial, options)
    if grade.encode(totals["best"]) != grade.encode(info["first_maximum"]):
        raise ValueError("Different original diagnostic ceiling")
    # No other summary depends on which tied best edit was chosen, only on
    # its positive gain. Require identical scores before comparing totals.
    totals["best"] = baseline
    for case in c.m.CASES:
        source = answers["cases"][case]["methods"]
        for name in ("neighbors", "best", *c.m.ARMS):
            ident = name in ("neighbors", "best")
            first = totals[name if ident else f"{case}-{name}-original"]
            if grade.encode(first) != grade.encode(source[name if ident else "corrected-" + name]):
                raise ValueError("Changed original outcomes")
    return dict(**result, hindsight=info)


def score(pin, original):
    if (
        c.PLAN.is_symlink()
        or digest(c.PLAN) != pin
        or grade.OUT.is_symlink()
        or digest(grade.OUT) != original
    ):
        raise ValueError("Supply the published diagnostic and main grades")
    plan, allowed = c.submission()
    if grade.encode(plan) != c.PLAN.read_bytes():
        raise ValueError("Changed diagnostic choices")
    answers = json.loads(grade.OUT.read_bytes())
    if answers["picks"] != plan["picks"] or answers["rules"] != c.study.PIN:
        raise ValueError("Different main experiment")
    draws = json.loads(c.study.PLAN.read_bytes())
    _, initial = grade.observations("initial", draws, answers["plan"])
    doc, options = grade.observations("alternatives", draws, answers["plan"], plan["picks"])
    if answers["measurements"] != g.stamp(doc):
        raise ValueError("Different alternatives")
    evidence = grade_choices(plan, allowed, initial, options, answers)
    return dict(
        version="repair-centering-1",
        rules=c.PIN,
        proposals=pin,
        reference=original,
        grader=digest(Path(__file__)),
        **evidence,
    )
