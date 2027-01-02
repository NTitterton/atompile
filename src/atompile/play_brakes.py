"""Score a two-cut choice and an optional opening challenge from compact launch records."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import brake_design as d
from . import brake_duel as duel
from . import brake_scores as score

STEPS = ("20fs", "5fs", "1.25fs")
BANDS = ("screen", "fine")
VERSION = "play-brakes-1"
EXAMPLE = Path("reports/brake-example.json")
PREDICTION = Path("reports/brake-example-answer.json")
MODEL = "82810802d0033bf156c696d5ad0c55ae8c61b0b0071e2c9956d7e1038894aa19"
SAMPLE = "99df4d9242cd58c07a9d5438f34f18312bb3c9244e0d698bb9b4f784bcda40f5"
LIMIT = 300_000


def ballot(drawing, answer, opening=None):
    completed = d.complete(drawing, answer)
    if opening is not None and (type(opening) is not int or not 0 <= opening < 16):
        raise ValueError("Opening must be an integer from 0 through 15")
    return dict(drawing=drawing, answer=answer, completed=completed, opening=opening)


def from_player(doc):
    """Check the public reader's format and consistency. This does not authenticate user input."""
    roles = ("designer",) if doc["policy"] == "base" else ("designer", "inspector")
    names = duel.required(doc["policy"], doc["seed"])
    if (
        doc["mode"] not in ("stored", "live")
        or doc["scale"] != duel.p.SCALE
        or doc["model"] != MODEL
        or (
            doc["mode"] == "live"
            and (doc["players"] != list(names) or doc["contexts"] not in (8, 16))
        )
        or ("inspector" in doc) != ("inspector" in roles)
    ):
        raise ValueError("Expected a Brake Players response")
    for role in roles:
        record = doc[role]
        values = record["probabilities"]
        i = record["marker"]
        if (
            type(i) is not int
            or not isinstance(values, list)
            or len(values) != 16
            or any(type(v) is not int or not 0 <= v <= doc["scale"] for v in values)
            or abs(sum(values) - doc["scale"]) > 8
            or i != values.index(max(values))
        ):
            raise ValueError("Inconsistent marker or probabilities")
    designer = doc["designer"]
    opening = None
    if "inspector" in roles:
        opening = doc["inspector"]["opening"]
        if opening != doc["inspector"]["marker"]:
            raise ValueError("Wrong opening")
    result = ballot(doc["drawing"], designer["answer"], opening)
    if (
        designer["completed"] != result["completed"]
        or designer["answer"] != d.ACTIONS[designer["marker"]]
    ):
        raise ValueError("Changed cut pair or drawing")
    return result


def rank(items, proposal):
    """Integer credits include zeros for every unsuccessful launch."""
    if set(items) != set(d.ACTIONS):
        raise ValueError("Need every possible completion")
    picked = proposal["answer"]
    ordered = sorted(items, key=lambda a: (-items[a]["credit"], a))
    total = items[picked]["credit"]
    high = items[ordered[0]]["credit"]
    best = [a for a in ordered if items[a]["credit"] == high]
    opportunities = []
    for j in range(16):
        values = {k: items[k]["openings"][j] for k in items}
        peak = max(values.values())
        opportunities.append(
            dict(
                opening=j,
                chosen=values[picked],
                best=peak,
                answers=sorted(a for a, v in values.items() if v == peak),
                gain=peak - values[picked],
            )
        )
    worst = max(x["gain"] for x in opportunities)
    ix = proposal["opening"]
    return dict(
        answer=picked,
        rank=1 + sum(items[k]["credit"] > total for k in ordered),
        tied=sorted(k for k in ordered if items[k]["credit"] == total),
        best=best,
        gap=high - total,
        chosen=items[picked],
        order=ordered,
        challenge=opportunities[ix] if ix is not None else None,
        most_room=[x["opening"] for x in opportunities if x["gain"] == worst],
        largest_gain=worst,
        alternatives=opportunities,
    )


def credit(rows):
    """Require all five passes at every included step on the same start."""
    mask = score.ALL
    units = np.zeros(score.N, dtype=np.int64)
    for sample in rows:
        mask &= sample.robust
        units += sample.rewards()
    units[~score.s.flags(mask)] = 0
    denominator = d.SCALE * len(rows)
    total = int(units.sum())
    return dict(
        robust=mask.bit_count(),
        credit=total,
        score=total / (score.N * denominator),
        openings=units.reshape(16, 8).sum(1).tolist(),
        mask=f"{mask:032x}",
    )


def evaluate(proposal, records, fine):
    submitted = ballot(proposal["drawing"], proposal["answer"], proposal["opening"])
    if (
        proposal != submitted
        or type(fine) is not bool
        or len(records) != 16
        or set(records) != set(d.choices(proposal["drawing"]))
    ):
        raise ValueError("Changed submission or completion set")
    steps = STEPS if fine else STEPS[:1]
    rows = {}
    for code, word in zip(d.ACTIONS, d.choices(proposal["drawing"]), strict=True):
        panel = records[word]
        if set(panel) != set(steps):
            raise ValueError("Missing or unexpected resolution")
        results = [score.Result.unpack(panel[k]) for k in steps]
        entry = dict(
            wheel=word,
            screen=credit(results[:1]),
            measurements={k: v.summary() for k, v in zip(steps, results, strict=True)},
        )
        if fine:
            entry["fine"] = credit(results[1:])
            if entry["fine"] != {**score.dual(*results[1:]), "openings": entry["fine"]["openings"]}:
                raise ValueError("Different paired reward")
        rows[code] = entry
    summaries = {}
    for n, k in enumerate(BANDS if fine else BANDS[:1], 1):
        items = {a: row[k] for a, row in rows.items()}
        summaries[k] = dict(
            **rank(items, submitted), divisor=score.N * n * d.SCALE, opening_divisor=8 * n * d.SCALE
        )
    return dict(
        launches=len(rows) * len(steps) * len(d.loads.LOADS) * score.N,
        choices=rows,
        summary=summaries,
    )


def report(proposal, records, source, fine):
    d.settings()
    if not source or not all(d.fingerprint(h) for h in source.values()):
        raise ValueError("Need field and source digests")
    outcome = evaluate(proposal, records, fine)
    return dict(
        version=VERSION,
        protocol=d.PIN,
        source=source,
        proposal=proposal,
        brakes_pN_nm=list(d.loads.LOADS),
        starts=score.N,
        fine=fine,
        traversals=2,
        digest=d.stamp(records),
        records=records,
        **outcome,
    )


def replay(doc):
    rebuilt = report(doc["proposal"], doc["records"], doc["source"], doc["fine"])
    if d.encode(doc) != d.encode(rebuilt):
        raise ValueError("Different masks, work or opening comparisons")
    return rebuilt


def brief(doc):
    def scaled(a):
        divisor = a["opening_divisor"]
        start = a["challenge"]
        return dict(
            robust=a["chosen"]["robust"],
            score=a["chosen"]["score"],
            rank=a["rank"],
            tied=a["tied"],
            best=a["best"],
            score_gap=a["gap"] / a["divisor"],
            opening_gain=start["gain"] / divisor if start else None,
            better_at_opening=start["answers"] if start and start["gain"] else [],
            largest_gain=a["largest_gain"] / divisor,
            openings=a["most_room"],
        )

    return dict(
        **doc["proposal"],
        brakes_pN_nm=doc["brakes_pN_nm"],
        starts=doc["starts"],
        launches_per_pass=doc["launches"],
        repeated=doc["traversals"] == 2,
        digest=doc["digest"],
        **{k: scaled(v) for k, v in doc["summary"].items()},
    )
