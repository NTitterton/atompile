"""Keep the exact registered probe when comparing launch resolutions."""

from __future__ import annotations

import numpy as np

from . import inspection_results as grades

c, p = grades.c, grades.p
SMALL = 2
N = 32
PANELS = ("5fs", "1.25fs")
COMPARE = (*PANELS, "both")
FIRST = ("2223302001332302", "2232231133113210")


def sample(words, choices, *, small):
    expected = SMALL if small else N
    if (
        len(words) != p.EVAL
        or tuple(words[:SMALL]) != FIRST
        or set(choices) != set(c.ROSTERS["tester"])
    ):
        raise ValueError("Different locked panel")
    group = p.DETAIL if small else c.ROSTERS["tester"]
    rows = [p.game.edits(w) for w in words[:expected]]
    names = [w for row in rows for w in row]
    if len(names) != expected * (1 + c.D) or len(set(names)) != len(names):
        raise ValueError("Expected all 49 drawings per question")
    lock = {k: choices[k][:expected] for k in group}
    for value in lock.values():
        if (
            value.shape != (expected, c.D)
            or value.dtype != np.int64
            or np.any(value < 0)
            or np.any(value >= c.T)
        ):
            raise ValueError("Invalid probe")
    return rows, lock


def selected(rows, choices):
    """A shared original is simulated once per distinct requested start per step."""
    if (
        len(rows) != SMALL
        or set(choices) != set(p.DETAIL)
        or any(len(row) != c.D + 1 for row in rows)
    ):
        raise ValueError("Wrong set for direct contact")
    tasks = set()
    for i, row in enumerate(rows):
        for ids in choices.values():
            for action, new in enumerate(row[1:]):
                code = int(ids[i, action])
                p.screen.pilot.start(code)
                tasks.add((row[0], code))
                tasks.add((new, code))
    return sorted(tasks)


def observed(rows, choices, results):
    """The same exact opening and condition are used on both sides of every edit."""
    masks = {}
    for name, assigned in choices.items():
        before = np.empty((len(rows), c.D), dtype=bool)
        after = np.empty_like(before)
        for i, row in enumerate(rows):
            for a, word in enumerate(row[1:]):
                probe = int(assigned[i, a])
                before[i, a] = results[row[0], probe]
                after[i, a] = results[word, probe]
        masks[name] = before, after
    return masks


def table(records):
    return {
        (key, i): bool(value)
        for key, outcome in records.items()
        for i, value in enumerate(p.screen.flags(outcome.passed))
    }


def evaluate(cases):
    """An original that no longer passes is a miss and remains in the denominator."""
    if set(cases) != set(PANELS) or any(set(v) != set(cases[PANELS[0]]) for v in cases.values()):
        raise ValueError("Expected the same players at both resolutions")
    result = {}
    hits = {}
    for step in COMPARE:
        tests = {}
        flags = {}
        for k in cases[PANELS[0]]:
            pairs = [cases[s][k] for s in PANELS] if step == "both" else [cases[step][k]]
            if any(
                a.shape != b.shape
                or a.dtype != bool
                or b.dtype != bool
                or a.shape != (len(a), c.D)
                or len(a) not in (N, SMALL)
                for a, b in pairs
            ):
                raise ValueError("Wrong number of launches or altered probe mask")
            live = np.logical_and.reduce([a for a, _ in pairs])
            fails = np.logical_and.reduce([~b for _, b in pairs])
            caught = live & fails
            flags[k] = caught
            tests[k] = dict(
                **grades.rate(caught),
                unavailable=grades.total(~live),
                edited_pass_at_least_once=grades.total(live & ~fails),
            )
        hits[step] = flags
        result[step] = dict(testers=tests, primary=grades.paired(*(flags[k] for k in p.PRIMARY)))
    if any(
        not np.array_equal(hits["both"][k], hits["5fs"][k] & hits["1.25fs"][k])
        for k in hits["both"]
    ):
        raise ValueError("Matched detections must agree")
    return result, hits


def compare(first, second):
    if set(first) != set(second):
        raise ValueError("Different testers")
    return {k: grades.paired(first[k], second[k]) for k in first}


def forecast(rows, choices, fields):
    if set(fields) != {w for row in rows for w in row}:
        raise ValueError("Incomplete field masks")
    trials = {}
    for j, step in enumerate(PANELS):
        flags = table({w: pair[j] for w, pair in fields.items()})
        trials[step] = observed(rows, choices, flags)
    return trials


def calculated(rows, choices, reference):
    trials = forecast(rows, choices, reference)
    scores, hits = evaluate(trials)
    disagreement = {
        k: dict(
            before=grades.total(trials["5fs"][k][0] != trials["1.25fs"][k][0]),
            after=grades.total(trials["5fs"][k][1] != trials["1.25fs"][k][1]),
        )
        for k in choices
    }
    return dict(
        scores=scores, disagreement=disagreement, matched=compare(hits["5fs"], hits["1.25fs"])
    )


def measured(rows, choices, reference, direct):
    keys = set(selected(rows, choices))
    if set(direct) != set(PANELS) or any(set(m) != keys for m in direct.values()):
        raise ValueError("Omitted or unrequested launch")
    expected = forecast(rows, choices, reference)
    actual = {k: observed(rows, choices, v) for k, v in direct.items()}
    projected, guess = evaluate(expected)
    measured, observed_hits = evaluate(actual)
    return dict(
        projected=projected,
        measured=measured,
        comparisons={k: compare(observed_hits[k], guess[k]) for k in COMPARE},
        launched={k: sum(flags.values()) for k, flags in direct.items()},
        disagreements={
            k: sum(
                bool((reference[word][i].passed >> code) & 1) != v
                for (word, code), v in direct[k].items()
            )
            for i, k in enumerate(PANELS)
        },
    )
