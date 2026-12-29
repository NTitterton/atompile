"""Pair decisions on identical practice prompts without using any model libraries."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from . import practice as s
from . import practice_scores as a

KEY = a.HOME / "key.json"
ANSWERS = Path("reports/practice-answers.json")
RESULT = Path("reports/practice-scores.json")
PLAYER = "sectors.2731503-league"
EXAMPLE = (a.HOME / "answers.jsonl", a.HOME / "reordered.jsonl")
PRIMARY = dict(
    output="optimal",
    light="optimal",
    diameter="optimal",
    forecast="optimal",
    mount="perfect",
    repair="gain",
    exchange="game",
)


def evaluate(items, rows, data, policy):
    """Use the file interface even for internal players. Audit individual letters."""
    text = [a.submission(rows, data, policy, view) for view in s.ORDERS]
    summary = s.evaluate(items, *text)
    answers = {}
    for lines, view in zip(text, s.ORDERS, strict=True):
        res, issues = s.submission(lines, items, view)
        if issues or summary["issues"][view]:
            raise ValueError("Internal submission did not cover each prompt exactly once")
        answers[view] = res
    for row, vector in zip(rows, data["scores"][policy], strict=True):
        letter, prob = answers[row["view"]][row["id"]]
        if letter != s.physical(a.choose(vector), row["view"]):
            raise ValueError("Different physical selection")
        if row["event"] == "forecast" and prob != s.probability(vector):
            raise ValueError("Different pass probability")
    return summary, answers, tuple(b"\n".join(t) + b"\n" for t in text)


def diagnosis(items, group):
    """Forecast confusion counts. Report rows by observed label and columns by reply."""
    table = [[0] * 6 for _ in range(6)]
    bins = [[] for _ in range(5)]
    for answers in group:
        for q in items:
            if q["event"] != "forecast":
                continue
            i, prob = answers["original"][q["id"]]
            table[q["truth"]][i] += 1
            bins[min(int(prob * len(bins)), len(bins) - 1)].append((prob, q["truth"] == 0))
    return dict(
        confusion=table,
        calibration=[
            dict(
                n=len(v),
                mean_probability=s.rate(math.fsum(p for p, _ in v), len(v)),
                pass_rate=s.rate(sum(ok for _, ok in v), len(v)),
            )
            for v in bins
        ],
    )


def collect(items, group):
    """Sum numerators first. A run with no qualifying machine adds no physical samples."""
    out = {}
    for view in s.ORDERS:
        counts = Counter()
        fields = defaultdict(lambda: defaultdict(list))
        letters = defaultdict(lambda: [0] * 6)
        for q in items:
            event = q["event"]
            if event == "forecast" and view == "rotated":
                continue
            for answers in group:
                answer = answers[view][q["id"]]
                counts[event] += 1
                for key, value in s.one(q, answer).items():
                    fields[event][key].append(value)
                # A half-turn permutation is its own inverse.
                letters[event][s.physical(answer[0], view)] += 1
        summary = {}
        for event, total in fields.items():
            values = Counter({k: math.fsum(v) for k, v in total.items()})
            summary[event] = s.summarize(event, values, counts[event])
            summary[event]["letters"] = letters[event]
        out[view] = summary
    rates = defaultdict(Counter)
    for answers in group:
        for event, metrics in s.stability(items, answers["original"], answers["rotated"]).items():
            rates[event].update({k: v for k, v in metrics.items() if k != "same_action_rate"})
    out["consistency"] = {
        k: dict(v, same_action_rate=v["same_action"] / v["cases"]) for k, v in rates.items()
    }
    out["forecast_table"] = diagnosis(items, group)
    return out


def changes(items, left, right):
    """Right minus left, pairing each question within a seed before taking any average."""
    result = {}
    for view in s.ORDERS:
        values = defaultdict(list)
        for first, second in zip(left, right, strict=True):
            for q in items:
                event = q["event"]
                if event == "forecast" and view == "rotated":
                    continue
                key = PRIMARY[event]
                start = s.one(q, first[view][q["id"]])[key]
                end = s.one(q, second[view][q["id"]])[key]
                values[event].append(end - start)
        result[view] = {
            event: dict(
                n=len(v),
                higher=sum(x > 0 for x in v),
                tied=v.count(0),
                lower=sum(x < 0 for x in v),
                delta=math.fsum(v) / len(v),
            )
            for event, v in values.items()
        }
    return result


def rule(items):
    return {
        view: {
            q["id"]: s.valid_rows({}, q, "rule", view)[0]
            for q in items
            if view == "original" or q["event"] != "forecast"
        }
        for view in s.ORDERS
    }


def compare(items, rows, data):
    scores = {}
    answers = {}
    example = None
    a.validate_scores(data, rows)
    for k in a.POLICIES:
        scores[k], answers[k], example_files = evaluate(items, rows, data, k)
        if k == PLAYER:
            example = example_files
    if not example:
        raise ValueError("Missing published example")
    controls = {method: s.compare(items, {}, {}, method=method) for method in s.BASELINES}
    baseline = rule(items)
    if controls["rule"] != s.compare(items, baseline["original"], baseline["rotated"]):
        raise ValueError("Different rule baseline")
    pooled = dict(base=collect(items, [answers["base"]]))
    contrasts = {"base-rule": changes(items, [baseline], [answers["base"]])}
    for family in a.FAMILIES:
        groups = dict(base=[answers["base"]] * len(a.SEEDS), rule=[baseline] * len(a.SEEDS))
        for role in a.ROLES:
            group = [answers[f"{family}.{seed}-{role}"] for seed in a.SEEDS]
            groups[role] = group
            pooled[f"{family}.{role}"] = collect(items, group)
        for after, before in (
            ("supervised", "base"),
            ("direct", "supervised"),
            ("league", "supervised"),
            ("league", "direct"),
            ("league", "base"),
            ("league", "rule"),
        ):
            contrasts[f"{family}.{after}-{before}"] = changes(items, groups[before], groups[after])
    return dict(
        example=dict(
            player=PLAYER,
            files={path.name: a.sha(raw) for path, raw in zip(EXAMPLE, example, strict=True)},
        ),
        scores=scores,
        controls=controls,
        seeds=list(a.SEEDS),
        pooled=pooled,
        primary=PRIMARY,
        paired=contrasts,
    ), example


def reproduce(record, replay, answers):
    note, data = a.load(record)
    a.verify_replay(note, record, replay)
    raw = ANSWERS.read_bytes()
    if a.sha(raw) != answers:
        raise ValueError("Changed practice answer receipt")
    proof = s.parse(raw)
    if (
        proof["version"] != "practice-answers-1"
        or proof["packet"] != s.RECEIPT
        or proof["scorer"] != a.sha(Path(s.__file__).read_bytes())
    ):
        raise ValueError("Different practice set or scoring function")
    items = s.load(KEY, proof["key_sha256"])
    scores, example = compare(items, a.questions(), data)
    if proof["controls"] != scores["controls"]:
        raise ValueError("Different control totals")
    return dict(
        version="practice-scores-1",
        packet=s.RECEIPT,
        record=record,
        replay=replay,
        answers=answers,
        reader=a.sha(Path(a.__file__).read_bytes()),
        comparison=a.sha(Path(__file__).read_bytes()),
        **scores,
    ), example
