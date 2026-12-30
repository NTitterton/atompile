"""Cross the stated shaft displacement with another displacement's single-edit measurements.

Each game keeps its own draft, rotary register and signed loads. No new choice
needs a physical answer until the requests have all been committed.
"""

from __future__ import annotations

from collections import Counter

from . import combination_tables as tables

q = tables.q
g = q.game
K = len(q.OFFSETS)
ROWS = len(q.TEST)
BLOCK = len(g.REGISTERS) * q.BANDS
DESIGNERS = tables.act.a.DESIGNERS
RULES = ("independent", "greedy")
SOURCES = (*DESIGNERS, *RULES)
FLAT = tuple(str(i) * 16 for i in range(4))
CASES = ("measurements", "placement", "together")
OBSERVATIONS = "e329cab426cdff4f40b9e7cf7e769c87f2579846a64ae7a85331dbad4d85262d"
SUBMISSION = "0d9ced7f0604d682f5e9f1420eff71860cd11d5bf8af8481beb05cbfd6779a61"
RESULTS = "157667ebe16ddd87387f9ecd007b68bcabe71f1ae2415647fc9a8768a25123aa"
ARCHIVE = "8713eed5dd7f8e545fd6fc95c07041d10acc4b21b92764c0d38a8e538eebb1ee"


def source(i, shift):
    """The matching request, shifted by complete groups in published offset order."""
    return (g.integer(i, ROWS) + BLOCK * g.integer(shift, K)) % ROWS


def swap(probes, shift):
    if len(probes) != ROWS or ROWS != BLOCK * K or K != 4:
        raise ValueError("Need all four placements in the original order")
    output = []
    for i, task in enumerate(q.TEST):
        j = source(i, shift)
        other = q.TEST[j]
        left, right = probes[i], probes[j]
        if (
            left.draft != right.draft
            or left.phases != 2
            or right.phases != 2
            or task.register != other.register
            or task.loads != other.loads
            or ((task.span, task.axial) == (other.span, other.axial)) != (shift == 0)
        ):
            raise ValueError("Unmatched request or changed draft")
        output.append(right)
    return output


def mode(values):
    """Tie break by smallest physical digit or word, with no physics labels."""
    counts = Counter(values)
    return min(counts, key=lambda k: (-counts[k], k))


def inventory(words):
    if len(words) != ROWS:
        raise ValueError("Expected a drawing on every request")
    for word in words:
        g.read(word)
    columns = list(zip(*words, strict=True))
    common = mode(words)
    hist = [Counter(row) for row in columns]
    return dict(
        distinct=len(set(words)),
        mode=common,
        frequency=words.count(common),
        digits="".join(mode(row) for row in columns),
        cuts=[[v[str(i)] for i in range(4)] for v in hist],
    )


def originals(picks, rules):
    if len(rules) != ROWS or set(picks) != set(DESIGNERS):
        raise ValueError("Missing reference policy")
    return {
        **picks,
        **{key: [row[key] for row in rules] for key in RULES},
    }


def anchors(original):
    if set(original) != set(SOURCES):
        raise ValueError("Incomplete baseline set")
    stock = {key: inventory(words) for key, words in original.items()}
    fixed = {word[0]: [word] * ROWS for word in FLAT}
    for key in SOURCES:
        for label in ("mode", "digits"):
            fixed[f"{label}/{key}"] = [stock[key][label]] * ROWS
    return stock, fixed


def assignments(drawings, i, d):
    """Matched 2 by 2 design for each ordered target-donor pair.

    Index each vector by the request printed in the prompt. The shift
    selects the origin of its measurement values, relative to that index.
    """
    if d == 0 or set(drawings) != set(range(K)):
        raise ValueError("Missing swap or unchanged displacement")
    j = source(i, d)
    return dict(
        measurements=drawings[d][i],
        placement=drawings[K - d][j],
        together=drawings[0][j],
    )


def contrasts(drawings):
    if set(drawings) != set(range(K)) or any(len(v) != ROWS for v in drawings.values()):
        raise ValueError("Expected one complete vector per shift")
    return [assignments(drawings, i, d) for i in range(ROWS) for d in range(1, K)]


def changes(first, second):
    """Count altered drawings and teeth across paired observations."""
    if not first or len(first) != len(second):
        raise ValueError("Expected paired choices")
    sites = [0] * 16
    count = 0
    for a, b in zip(first, second, strict=True):
        g.read(a)
        g.read(b)
        count += a != b
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            sites[j] += x != y
    return dict(pairs=len(first), drawings=count, teeth=sum(sites), by_tooth=sites)
