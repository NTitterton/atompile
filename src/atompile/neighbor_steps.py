"""Check unchanged repair proposals at both shorter steps. Intersect per start before grading."""

from __future__ import annotations

from . import launch_refinement as previous
from . import neighbor_results as assessment

m, g = assessment.m, assessment.game
s = g.screen
METHODS = m.SELECTED
PHASES = previous.PHASES
unique = previous.unique
read = previous.read
totals = previous.totals
DIRECT = 4


def requested(words, note):
    if (
        len(words) != assessment.N
        or len(set(words)) != assessment.N
        or note["words"] != g.stamp(words)
    ):
        raise ValueError("Different panel")
    proposals = m.choices(note["picks"])
    answer = []
    seen = set()
    for i, w in enumerate(words):
        menu = g.edits(w)
        chosen = {k: menu[1 + proposals[k][i]] for k in METHODS}
        row = dict(draft=w, **chosen)
        names = set(row.values())
        if len(names) < 2 or seen & names:
            raise ValueError("Overlapping drawings or unchanged proposal")
        seen.update(names)
        answer.append(row)
    return answer


def record(case, masks):
    draft = case["draft"]
    menu = g.edits(draft)
    start = masks[draft]
    if set(case) != {"draft", *METHODS} or any(case[k] not in menu[1:] for k in METHODS):
        raise ValueError("Invalid submitted repair")
    moves = {}
    for method in METHODS:
        word = case[method]
        metric = assessment.reference.compare(start, masks[word])
        moves[method] = dict(
            **metric,
            action=menu.index(word) - 1,
            word=word,
            speed=sum(metric["by_type"][:4]),
            torque=sum(metric["by_type"][4:]),
        )
    return dict(draft=draft, initial=start.bit_count(), methods=moves)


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


def describe(rows):
    if len(rows) not in (assessment.N, DIRECT):
        raise ValueError("Expected the complete panel or just the direct checks")
    return dict(
        initial=sum(t["initial"] for t in rows),
        paired={
            left + "-minus-" + right: assessment.paired(
                assessment.extract(rows, left),
                assessment.extract(rows, right),
                interval=len(rows) == assessment.N,
            )
            for left, right in m.PAIRINGS[:2]
        },
        methods={k: totals(rows, k) for k in METHODS},
    )


def classify(cases, records):
    names = unique(cases)
    raw = read(records, names)
    masks = {
        phase: {word: row[j].passed for word, row in raw.items()}
        for j, phase in enumerate(PHASES[:2])
    }
    return paired(cases, masks)


def summary(cases, records):
    rows, counts = classify(cases, records)
    return dict(
        drawings=len(records),
        counts=counts,
        identical={
            left + "-and-" + right: sum(case[left] == case[right] for case in cases)
            for left, right in m.PAIRINGS[:2]
        },
        results={phase: describe(by_draft) for phase, by_draft in rows.items()},
        first_four=rows["both"][:DIRECT],
    )


def shifts(coarse, fine, method):
    """Compare gains and changes to keep/revert decisions on the identical set of edits."""
    table = []
    for x, y in zip(coarse, fine, strict=True):
        a, b = x["methods"][method], y["methods"][method]
        if x["draft"] != y["draft"] or a["word"] != b["word"] or a["action"] != b["action"]:
            raise ValueError("Different submitted drawing or draft order")
        table.append([a["change"], b["change"]])
    accepted = [(earlier, later) for earlier, later in table if earlier > 0]
    return dict(
        changes=table,
        earlier_accepts=len(accepted),
        retained=sum(later > 0 for _, later in accepted),
        became_worse=sum(later < 0 for _, later in accepted),
        new_accepts=sum(earlier <= 0 < later for earlier, later in table),
        became_tied=sum(later == 0 for _, later in accepted),
        switched=sum((earlier > 0) != (later > 0) for earlier, later in table),
        total_change=sum(max(0, later) - max(0, earlier) for earlier, later in table),
    )


def comparison(cases, records, original):
    panels, _ = classify(cases, records)
    return {k: {key: shifts(original, rows, key) for key in METHODS} for k, rows in panels.items()}
