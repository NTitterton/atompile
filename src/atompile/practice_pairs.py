"""Physical comparisons after exchanging two letters. No model or numerical packages needed."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from . import inkling_practice as ink
from . import practice as scorer
from . import practice_compare as comparison
from . import practice_scores as packet

INPUTS = {
    "gpt": "de27942e578a821d3607458b1af3d784008f0e74ce215edbd869fbae06bbbd20",
    "proof": "ca7891ca35b747fd91120c6a319c7e7a7fbeb5e2fec7b7b1368dbdd4bfcf72a1",
    "inkling": "bc77c448c5f2c1158c72e6ccbeb3dee5cd75bccd8e2fb0d387723d1637390e84",
    "repeat": "5dbcc9b7cb6e997244bd97bbd3e9c33b42f663a2324af73bac662e8bb73a9ddd",
}
RECORD = Path("reports/practice-pairs.json")
RESULT = Path("reports/practice-pairs-scores.json")
EVENTS = scorer.OPTIMIZE + scorer.GAMES
PAIRS = ((0, 3), (1, 4), (2, 5))
VIEWS = ("original", "rotated", "combined")
PLAYERS = (*packet.POLICIES, "inkling")
GROUPS = {
    "base": ["base"],
    "inkling": ["inkling"],
    **{
        f"{family}.{role}": [f"{family}.{seed}-{role}" for seed in packet.SEEDS]
        for family in packet.FAMILIES
        for role in packet.ROLES
    },
}


def sign(delta):
    return "+" if delta > 0 else "-" if delta < 0 else "="


def preferences(first, second):
    """Positive means the member shown earlier in the original prompt."""
    packet.choose(first)
    packet.choose(second)
    values = []
    for i, j in PAIRS:
        if scorer.physical(i, "rotated") != j or scorer.physical(j, "rotated") != i:
            raise ValueError("The indicated letters did not trade places")
        a, b = first[i], first[j]
        c, d = second[j], second[i]
        values.append((sign(a - b), sign(c - d), sign(math.fsum([a, -b, c, -d]))))
    return tuple("".join(v) for v in zip(*values, strict=True))


def identifiers(event):
    return [f"{event}.{i:03d}" for i in range(scorer.COUNT[event])]


def encode(rows, values):
    by_id = {}
    for q, scores in zip(rows, values, strict=True):
        key = (q["view"], q["id"])
        if key in by_id or q["id"].split(".")[0] != q["event"]:
            raise ValueError("Duplicate or inconsistent question")
        by_id[key] = scores
    result = {}
    for event in EVENTS:
        signs = [
            preferences(*(by_id.pop((view, name)) for view in scorer.ORDERS))
            for name in identifiers(event)
        ]
        result[event] = {
            view: "".join(v) for view, v in zip(VIEWS, zip(*signs, strict=True), strict=True)
        }
    if set(by_id) != {("original", key) for key in identifiers("forecast")}:
        raise ValueError("Unexpected unpaired questions")
    return result


def agreement(series):
    """Count the same preference in physical order, reversed preference and ties."""
    ab = list(zip(series["original"], series["rotated"], strict=True))
    same = sum(a == b != "=" for a, b in ab)
    tied = sum("=" in pair for pair in ab)
    return dict(
        comparisons=len(ab),
        same=same,
        reversed=len(ab) - same - tied,
        one_or_both_tied=tied,
        combined_tied=series["combined"].count("="),
    )


def record():
    """Only the public prompts and predictions enter this record."""
    note, raw = packet.load(INPUTS["gpt"])
    packet.verify_replay(note, INPUTS["gpt"], INPUTS["proof"])
    first = ink.read(ink.RECORD, INPUTS["inkling"])
    repeat = ink.read(ink.REPEAT, INPUTS["repeat"])
    if not ink.compare(first, repeat)["identical"]:
        raise ValueError("Different Inkling predictions")
    rows = packet.questions()
    data = dict(raw["scores"], inkling=[q["logits"] for q in first["records"]])
    votes = {name: encode(rows, data[name]) for name in PLAYERS}
    groups = {}
    for key, members in GROUPS.items():
        groups[key] = {}
        for event in EVENTS:
            total = Counter()
            for member in members:
                total.update(agreement(votes[member][event]))
            groups[key][event] = dict(total)
    return dict(
        version="practice-pairs-1",
        questions=scorer.RECEIPT,
        inputs=INPUTS,
        module=packet.sha(Path(__file__).read_bytes()),
        preferences=votes,
        agreement=groups,
    )


def target(q, i, j):
    """Compare two actual machines. Ties on the primary physical quantity stay tied."""
    a, b = q["choices"][i], q["choices"][j]
    if q["event"] in scorer.OPTIMIZE:
        if a["none"] or b["none"]:
            return "none", "="
        if a["qualified"] != b["qualified"]:
            return "eligibility", sign(int(a["qualified"]) - int(b["qualified"]))
        if not a["qualified"]:
            return "neither", "="
        return "performance", sign(b["rank"][0] - a["rank"][0])
    if q["event"] not in scorer.GAMES:
        raise ValueError("Expected two presentations")
    v, w = (scorer.service(choice["passed"]) for choice in (a, b))
    return ("perfect" if (v == 1.0) != (w == 1.0) else "partial"), sign(v - w)


def contests(items, event):
    rows = {q["id"]: q for q in items if q["event"] == event}
    kept = []
    skipped = Counter()
    for n, name in enumerate(identifiers(event)):
        for k, (i, j) in enumerate(PAIRS):
            task, side = target(rows[name], i, j)
            if side == "=":
                skipped[task if task in ("none", "neither") else "equal"] += 1
            else:
                kept.append((name, 3 * n + k, task, side))
    return kept, dict(skipped)


def stats(kept, series):
    """Give each informative question equal weight. Keep unweighted counts as well."""
    if not kept:
        return None
    credit = defaultdict(list)
    counts = {v: Counter() for v in VIEWS}
    for name, index, _, correct in kept:
        for member in series:
            for v in VIEWS:
                answer = member[v][index]
                points = 2 if correct == answer else 1 if answer == "=" else 0
                counts[v][points] += 1
                credit[name, v].append(points)
    names = sorted({r[0] for r in kept})

    def mean(values):
        return math.fsum(values) / len(values)

    by_view = {v: [mean(credit[q, v]) / 2 for q in names] for v in VIEWS}
    summary = {
        v: dict(
            better=c[2],
            worse=c[0],
            tied=c[1],
            accuracy=mean(by_view[v]),
        )
        for v, c in counts.items()
    }
    delta = [
        (2 * sum(credit[q, "combined"]) - sum(credit[q, "original"]) - sum(credit[q, "rotated"]))
        / (4 * len(credit[q, "combined"]))
        for q in names
    ]
    return dict(
        questions=len(names),
        pairs=len(kept),
        players=len(series),
        views=summary,
        gain=mean(delta),
        improved=sum(d > 0 for d in delta),
        declined=sum(d < 0 for d in delta),
    )


def collect(kept, series):
    kinds = sorted({r[2] for r in kept})
    return dict(
        all=stats(kept, series),
        by_task={k: stats([r for r in kept if r[2] == k], series) for k in kinds},
        by_side={k: stats([r for r in kept if r[3] == k], series) for k in ("+", "-")},
    )


def evaluate(items, votes):
    events = {}
    for event in EVENTS:
        kept, skipped = contests(items, event)
        events[event] = dict(
            eligible=len(kept),
            skipped=skipped,
            groups={k: collect(kept, [votes[m][event] for m in g]) for k, g in GROUPS.items()},
            players={k: stats(kept, [votes[k][event]]) for k in PLAYERS},
        )
    return events


def grade(pin, answer):
    raw = RECORD.read_bytes()
    note = record()
    if packet.sha(raw) != pin or packet.encode(note) != raw:
        raise ValueError("Different paired preferences")
    key = comparison.ANSWERS.read_bytes()
    proof = scorer.parse(key)
    if (
        packet.sha(key) != answer
        or proof["version"] != "practice-answers-1"
        or proof["packet"] != scorer.RECEIPT
        or proof["scorer"] != packet.sha(Path(scorer.__file__).read_bytes())
    ):
        raise ValueError("Different answer receipt or scorer")
    items = scorer.load(comparison.KEY, proof["key_sha256"])
    return dict(
        version="practice-pairs-scores-1",
        preferences=pin,
        answers=answer,
        events=evaluate(items, note["preferences"]),
    )
