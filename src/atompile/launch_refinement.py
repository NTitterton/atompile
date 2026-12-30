"""Test the same submitted edits with a finer integrator and full mechanical moments."""

from __future__ import annotations

from . import launch_results as grade

c, g, s = grade.c, grade.g, grade.s
METHODS = ("table", "ensemble")
FIRST = "2131122110022231"
REFERENCE = "0" * 16
EXAMPLE = g.NEW
CONTACT = (0, EXAMPLE)
PHASES = ("5fs", "1.25fs", "both")


def requested(panel, note):
    words = c.batch(panel)
    if words[0] != FIRST or words[EXAMPLE] != REFERENCE:
        raise ValueError("Different reference or first new request")
    proposals = note["picks"]
    cases = []
    for i, word in enumerate(words[: EXAMPLE + 1]):
        req = {"draft": word}
        for method in METHODS:
            j = proposals["moves"][method][i]
            w = proposals["edited"][method][i]
            if type(j) is not int or not 0 <= j < 48 or w != g.edits(word)[j + 1]:
                raise ValueError("Not the locked repair")
            req[method] = w
        cases.append(req)
    used = set()
    for q in cases:
        names = set(q.values())
        if len(names) < 2 or names & used:
            raise ValueError("Overlapping repair requests")
        used.update(names)
    return cases


def unique(cases):
    return sorted({v for row in cases for v in row.values()})


def record(case, masks):
    start = masks[case["draft"]]
    moves = {}
    for method in METHODS:
        target = masks[case[method]]
        one = grade.compare(start, target)
        if sum(one["by_type"]) != one["change"]:
            raise ValueError("Inconsistent motor groups")
        moves[method] = dict(
            **one, word=case[method], speed=sum(one["by_type"][:4]), torque=sum(one["by_type"][4:])
        )
    return dict(draft=case["draft"], initial=start.bit_count(), methods=moves)


def exact(cases, masks):
    if set(masks) != set(unique(cases)):
        raise ValueError("Missing or extra launch pattern")
    return [record(case, masks) for case in cases]


def paired(cases, mask):
    if set(mask) != set(PHASES[:2]) or set(mask["5fs"]) != set(mask["1.25fs"]):
        raise ValueError("Need matching timesteps")
    five, fine = [mask[k] for k in PHASES[:2]]
    both = {w: five[w] & fine[w] for w in five}
    panels = {**mask, "both": both}
    rows = {k: exact(cases, m) for k, m in panels.items()}
    counts = dict(
        total=128 * len(five),
        five=sum(m.bit_count() for m in five.values()),
        fine=sum(m.bit_count() for m in fine.values()),
        matched=sum(m.bit_count() for m in both.values()),
        changed=sum((five[w] ^ fine[w]).bit_count() for w in five),
    )
    return rows, counts


def totals(rows, method):
    n = len(rows)
    attempts = [row["methods"][method] for row in rows]
    changed = [t["change"] for t in attempts]
    gains = [t for t in attempts if t["gain"] > 0]
    return dict(
        requests=n,
        total=sum(v["gain"] for v in attempts),
        mean=sum(v["gain"] for v in attempts) / n,
        mean_raw=sum(changed) / n,
        better=len(gains),
        same=changed.count(0),
        worse=sum(v < 0 for v in changed),
        accepted_speed=sum(v["speed"] for v in gains),
        accepted_torque=sum(v["torque"] for v in gains),
        accepted_new=sum(v["added"] for v in gains),
        accepted_lost=sum(v["lost"] for v in gains),
    )


def describe(rows):
    if len(rows) != EXAMPLE + 1 or rows[EXAMPLE]["draft"] != REFERENCE:
        raise ValueError("Keep the original reference out of the test set")
    new = rows[:EXAMPLE]
    return dict(
        initial=sum(t["initial"] for t in new),
        example=rows[EXAMPLE],
        first=rows[0],
        paired=grade.paired(new, ["ensemble"], ["table"]),
        methods={k: totals(new, k) for k in METHODS},
    )


def read(records, names):
    if not records or [v[0] for v in records] != names or len(set(names)) != len(names):
        raise ValueError("Missing, repeated or reordered drawings")
    out = {}
    for word, x, y in records:
        s.number(word)
        out[word] = (s.Outcome.unpack(x), s.Outcome.unpack(y))
    return out


def summary(cases, records):
    names = unique(cases)
    origin = read(records, names)
    values = {
        phase: {k: v[j].passed for k, v in origin.items()} for j, phase in enumerate(PHASES[:2])
    }
    rows, change = paired(cases, values)
    return dict(
        drawings=len(names),
        counts=change,
        same_repair=sum(row["table"] == row["ensemble"] for row in cases[:EXAMPLE]),
        results={phase: describe(by_draft) for phase, by_draft in rows.items()},
    )


def comparison(cases, records, coarse):
    """Freeze both estimates before comparing their accepted improvements."""
    short = read(records, unique(cases))
    exact_mask = {w: x.passed & y.passed for w, (x, y) in short.items()}
    fine = exact(cases, exact_mask)
    if len(coarse) != c.N or any(
        t["draft"] != x["draft"] for t, x in zip(coarse[: EXAMPLE + 1], fine, strict=True)
    ):
        raise ValueError("Different draft sequence")
    result = {}
    for k in METHODS:
        skew = []
        for i in range(EXAMPLE + 1):
            a, b = (q[i]["methods"][k] for q in (coarse, fine))
            if a["word"] != b["word"]:
                raise ValueError("Repaired drawings differ")
            skew.append([a["change"], b["change"]])
        new = skew[:EXAMPLE]
        positive = [(x, y) for x, y in new if x > 0]
        result[k] = dict(
            changes=skew,
            coarse_wins=len(positive),
            both=sum(y > 0 for _, y in positive),
            became_worse=sum(y < 0 for _, y in positive),
            missed=sum(x <= 0 < y for x, y in new),
            lost_gain=sum(max(0, x) - max(0, y) for x, y in new),
        )
    return result
