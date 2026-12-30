"""Portable machine practice. Questions, measured choices and predictions are separate.

Use questions() alone to obtain the two original prompt files. Read the
physical outcomes only after submission. All scores concern public practice.
"""

from __future__ import annotations

import re

from . import guide, tables
from . import practice as scorer
from . import practice_pairs as pairs
from . import practice_scores as packet
from .snapshot import Snapshot

NAME = "machine-practice"
ROOT = tables.DEFAULT / NAME
PLAYERS = pairs.PLAYERS
N = dict(original=sum(scorer.COUNT.values()), rotated=packet.N - sum(scorer.COUNT.values()))
QUESTIONS = {
    "original": "c56e96672a133992928b69dd686942c6f0f795e56af40b577fa5821b8d71d052",
    "rotated": "0113b467996f28f3e22b600c33dddf5d3f257385d1af05b1a7d686044a29206d",
}
COUNTS = dict(
    questions=N,
    answers={"practice": N["original"]},
    options={"practice": 6 * N["original"]},
    decisions={v: len(PLAYERS) * n for v, n in N.items()},
)


def evidence(root=ROOT, *, sha256=None):
    """Only the manifest must be present initially. Data shards are opened on request."""
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Supply the trusted Machine Practice manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected practice inventory")
    return db


def records(db, name, part, **options):
    for batch in db.batches(name, part, **options):
        yield from batch.to_pylist()


def jsonl(rows):
    return b"".join(packet.encode(r) + b"\n" for r in rows)


def questions(db, view="original"):
    """Read only the named questions split and verify its exact JSON Lines representation."""
    if view not in N:
        raise ValueError("Unknown order")
    rows = list(records(db, "questions", view))
    if len(rows) != N[view] or packet.sha(jsonl(rows)) != QUESTIONS[view]:
        raise ValueError("Changed prompts or order")
    return rows


def ids(view):
    if view not in N:
        raise ValueError("Unknown order")
    for event, n in scorer.COUNT.items():
        if event != "forecast" or view == "original":
            for i in range(n):
                yield event, f"{event}.{i:03d}"


def answer(item):
    letters = scorer.LETTERS
    best = scorer.best(item)

    def winners(view):
        return [k for i, k in enumerate(letters) if scorer.physical(i, view) in best]

    return dict(
        id=item["id"],
        event=item["event"],
        original=winners("original"),
        rotated=[] if item["event"] == "forecast" else winners("rotated"),
        item_json=packet.encode(item).decode(),
    )


def key(db):
    """Read the scoring key, including all ties, without reading any player's predictions."""
    items = []
    for row, (event, uid) in zip(records(db, "answers", "practice"), ids("original"), strict=True):
        q = scorer.parse(row["item_json"])
        if (q["event"], q["id"]) != (event, uid) or row != answer(q):
            raise ValueError("Changed question, tie or letter mapping")
        items.append(q)
    return scorer.validate(dict(version=scorer.VERSION, receipt=scorer.RECEIPT, items=items))


def option(item, j):
    """Project the key onto physical options. Unmeasured fields remain null."""
    move = item["choices"][j]
    mass = move.get("mass_mDa")
    return dict(
        id=item["id"],
        event=item["event"],
        original=scorer.LETTERS[j],
        rotated=None if item["event"] == "forecast" else scorer.LETTERS[(j + 3) % 6],
        action_json=packet.encode(move["action"]).decode(),
        optimal=j in scorer.best(item),
        is_none=move.get("none"),
        qualified=move.get("qualified"),
        mass_Da=None if mass is None else mass / 1000,
        diameter_A=move.get("diameter_A"),
        within_budget=move.get("within_budget"),
        cycle=move.get("cycle"),
        floor_pN_nm=move.get("floor_pN_nm"),
        minimum_power_nW=move.get("minimum_power_nW"),
        peak_input_eV=move.get("peak_input_eV"),
        starts=move.get("starts"),
        passing=move.get("passing"),
        passed=move.get("passed"),
        installed=move.get("installed"),
    )


def decision(player, view, event, uid, logits):
    i = packet.choose(logits)
    return dict(
        player=player,
        view=view,
        id=uid,
        event=event,
        answer=scorer.LETTERS[i],
        original_letter=scorer.LETTERS[scorer.physical(i, view)],
        probability=scorer.probability(logits) if event == "forecast" else None,
        logits=logits,
    )


def window(player, view="original"):
    """Row range for a single player. Each occupies exactly one shard per order."""
    if player not in PLAYERS or view not in N:
        raise ValueError("Unknown player or order")
    return dict(offset=N[view] * PLAYERS.index(player), take=N[view])


def predictions(db, player, view="original"):
    rows = list(records(db, "decisions", view, **window(player, view)))
    for row, (event, uid) in zip(rows, ids(view), strict=True):
        expected = decision(player, view, event, uid, row["logits"])
        if row != expected:
            raise ValueError("Changed player, logits, letter, probability or question")
    return rows


def replies(db, player, view="original"):
    """JSON Lines bytes, accepted by the same scorer as external submissions."""
    return jsonl(
        {k: row[k] for k in ("id", "answer", "probability") if row[k] is not None}
        for row in predictions(db, player, view)
    )


def evaluate(db, original, rotated=None):
    """Score JSON Lines bytes, text or iterables of lines exactly as in score.py."""

    def lines(value):
        return value.splitlines() if isinstance(value, (str, bytes)) else value

    return scorer.evaluate(key(db), lines(original), lines(rotated))
