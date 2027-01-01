"""Recover exact AtomBench answers and compare paired launches from two public tables.

The prompt text stays in Event Prompts. JSON Lines here contain the constrained
model responses, including any errors of judgment. They are not answer keys.
"""

from __future__ import annotations

import json
import math
import re
from itertools import islice

from atombench import files

from . import direct_events as policy
from . import direct_grades as grades
from . import event_prompts as questions
from . import guide, tables
from .practice_tables import records
from .snapshot import Snapshot

NAME = "event-results"
DIRECTORY = tables.DEFAULT / NAME
BASE = "gpt-oss/base"
LEAGUE = "gpt-oss/league"
PRIMARY = "inspect_design"
DESIGN = (PRIMARY, "preserve")
SEEDS = {k: (2731506 if k.startswith(("sign_", "torque_")) else 2731503) for k in questions.EVENTS}
METRICS = {
    "inspect_design": ("strict", "drafts", True),
    "inspect_test": ("caught", "edits", True),
    "preserve": ("wins", "drafts", True),
    "sign_forecast": ("brier", "mean squared error", False),
    "sign_inspect": ("focused", "weighted squared error", True),
    "support_load": ("hit", "repairs", True),
    "support_repair": ("mean_mdeg", "millidegrees", True),
    "torque_bid": ("mean_pN_nm", "pN nm", True),
    "torque_forecast": ("mean_pN_nm", "pN nm", True),
}
COUNTS = dict(
    answers={k: 14 * e.count for k, e in questions.EVENTS.items()},
    scores={k: 14 for k in questions.EVENTS},
)
SAME = ("event", "role", "player", "model", "phase", "seed", "ensemble")
ANSWER = (
    *SAME,
    "position",
    "unit",
    "case_index",
    "view",
    "id",
    "prompt_sha256",
    "reply",
    "before",
    "after",
    "gained",
    "lost",
    "win",
    "caught_mask",
)
SCORE = (
    *SAME,
    "prompts",
    "units",
    "metric",
    "value",
    "scale",
    "higher_is_better",
    "grade",
    "answers_sha256",
    "questions_sha256",
)
HEX = "[0-9a-f]"


def players(split):
    questions.definition(split)
    seed = SEEDS[split]
    return (
        BASE,
        *(f"gpt-oss/{p}-{i}" for p in policy.PHASES for i in range(seed, seed + 3)),
        *("gpt-oss/" + p for p in policy.PHASES),
        "inkling/base",
    )


def identity(split, player):
    spec = questions.definition(split)
    if player not in players(split):
        raise ValueError("Unknown player on this task")
    model, tag = player.split("/")
    phase, _, seed = tag.partition("-")
    return dict(
        event=spec.event,
        role=spec.role,
        player=player,
        model=model,
        phase=phase,
        seed=int(seed) if seed else None,
        ensemble=not seed and phase != "base",
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch(HEX + "{64}", sha256):
        raise ValueError("Provide a trusted Event Results manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected Event Results inventory")
    return db


def unpack(text):
    """Require one canonical, finite JSON object, with no duplicate keys."""
    if type(text) is not str or len(text) > 65536:
        raise ValueError("Expected a short JSON object")
    item = json.loads(text)
    if type(item) is not dict or files.encode(item).decode() != text:
        raise ValueError("Changed JSON or duplicate key")
    return item


def vector(items, n, unit=True):
    return (
        type(items) is list
        and len(items) == n
        and all(type(x) is float and 0 <= x <= 1 for x in items)
        and (not unit or math.isclose(math.fsum(items), 1, rel_tol=1e-12))
    )


def valid(field, value):
    if field == "move":
        return type(value) is int and 0 <= value < 48
    if field == "checks":
        return (
            type(value) is list
            and len(value) == 48
            and all(type(x) is int and 0 <= x < 128 for x in value)
        )
    if field == "axes":
        return type(value) is list and len(value) == 4 and all(vector(v, 4) for v in value)
    if field == "choice":
        return vector(value, 4)
    if field == "torque_pN_nm":
        return type(value) is int and value in policy.TORS
    return field in ("probabilities", "weights") and vector(value, 8, field == "weights")


def mask(text, digits=32):
    if type(text) is not str or not re.fullmatch(HEX + "{" + str(digits) + "}", text):
        raise ValueError("Expected a fixed-width lower-case hex mask")
    return int(text, 16)


def changes(split, value, before=None, after=None, caught_mask=None):
    gained = lost = win = None
    if split in DESIGN:
        old, new = mask(before), mask(after)
        gained = (new & ~old).bit_count()
        lost = (old & ~new).bit_count()
        win = gained > 0 and lost == 0
        if caught_mask is not None:
            raise ValueError("Unexpected inspection")
    elif split == "inspect_test":
        old = mask(before)
        mask(caught_mask, 12)
        if after is not None or any(not (old >> j) & 1 for j in value):
            raise ValueError("Each test must select a previously passing start")
    elif any(v is not None for v in (before, after, caught_mask)):
        raise ValueError("Unexpected launch record for this event")
    return dict(
        before=before, after=after, gained=gained, lost=lost, win=win, caught_mask=caught_mask
    )


def answer(
    split, player, i, identifier, prompt_sha256, reply, *, before=None, after=None, caught_mask=None
):
    spec = questions.definition(split)
    unit, case, view = questions.grouping(split, i)
    obj = unpack(reply)
    if (
        type(identifier) is not str
        or not identifier
        or set(obj) != {"id", spec.field}
        or obj["id"] != identifier
        or type(prompt_sha256) is not str
        or not re.fullmatch(HEX + "{64}", prompt_sha256)
        or not valid(spec.field, obj[spec.field])
    ):
        raise ValueError("Illegal or misaligned response")
    return dict(
        **identity(split, player),
        position=i,
        unit=unit,
        case_index=case,
        view=view,
        id=identifier,
        prompt_sha256=prompt_sha256,
        reply=reply,
        **changes(split, obj[spec.field], before, after, caught_mask),
    )


def score(split, player, grade, answers_sha256):
    spec = questions.definition(split)
    metric, scale, higher = METRICS[split]
    body = unpack(grade)
    if split == "preserve":
        main = body.get("score")
    elif split.startswith("torque_"):
        main = body.get("result")
    else:
        main = body
    summary = body.get("score", body)
    invalid = summary.get("invalid") if isinstance(summary, dict) else None
    if (
        type(main) is not dict
        or type(invalid) is not int
        or invalid != 0
        or body.get("issues") != {}
        or type(main.get(metric)) not in (int, float)
        or not math.isfinite(main[metric])
        or type(answers_sha256) is not str
        or not re.fullmatch(HEX + "{64}", answers_sha256)
    ):
        raise ValueError("Invalid or incomplete model grade")
    return dict(
        **identity(split, player),
        prompts=spec.count,
        units=questions.grouping(split, spec.count - 1)[0] + 1,
        metric=metric,
        value=float(main[metric]),
        scale=scale,
        higher_is_better=higher,
        grade=grade,
        answers_sha256=answers_sha256,
        questions_sha256=spec.sha256,
    )


def same(row, expected):
    return (
        type(row) is dict
        and row == expected
        and all(type(row[k]) is type(v) for k, v in expected.items())
    )


def scores(db, split=PRIMARY):
    """Return the fourteen score rows with no answer shards needed."""
    result = {}
    for p, row in zip(players(split), records(db, "scores", split), strict=True):
        if set(row) != set(SCORE) or not same(
            row, score(split, p, row["grade"], row["answers_sha256"])
        ):
            raise ValueError("Changed score row")
        result[p] = row
    return result


def packet(rows):
    return "".join(r["reply"] + "\n" for r in rows).encode()


def validate(split, player, summary, rows):
    n = questions.definition(split).count
    if (
        len(rows) != n
        or set(summary) != set(SCORE)
        or not same(summary, score(split, player, summary["grade"], summary["answers_sha256"]))
    ):
        raise ValueError("Wrong score or answer count")
    ids = set()
    for i, r in enumerate(rows):
        if (
            set(r) != set(ANSWER)
            or not same(
                r,
                answer(
                    split,
                    player,
                    i,
                    r["id"],
                    r["prompt_sha256"],
                    r["reply"],
                    before=r["before"],
                    after=r["after"],
                    caught_mask=r["caught_mask"],
                ),
            )
            or r["id"] in ids
        ):
            raise ValueError("Changed response metadata or sequence")
        ids.add(r["id"])
    if files.digest(packet(rows)) != summary["answers_sha256"]:
        raise ValueError("Changed answer file")
    actual = unpack(summary["grade"])
    if split in DESIGN:
        if sum(r["win"] for r in rows) != grades.strict(actual):
            raise ValueError("Strict wins changed")
        gained = sum(r["gained"] for r in rows)
        lost = sum(r["lost"] for r in rows)
        broken = sum(r["lost"] > 0 for r in rows)
        if split == "preserve":
            metrics = actual["score"]
            reported = metrics["total_recovered"], metrics["total_broken"], metrics["lost_any"]
        else:
            reported = actual["restored"], actual["lost"], actual["damaged"]
        if (gained, lost, broken) != reported:
            raise ValueError("Launch counts changed")
    elif (
        split == "inspect_test"
        and sum(mask(r["caught_mask"], 12).bit_count() for r in rows) != actual["caught"]
    ):
        raise ValueError("Failed start count changed")
    return rows


def entries(db, split=PRIMARY, player=LEAGUE):
    """Stream just one player's section and verify it before returning any replies."""
    identity(split, player)
    n = questions.definition(split).count
    rows = records(db, "answers", split, offset=players(split).index(player) * n, take=n)
    return validate(split, player, scores(db, split)[player], list(rows))


def answers(db, split=PRIMARY, player=LEAGUE):
    """Rebuild the original JSON Lines submission, including its final line break."""
    return packet(entries(db, split, player))


def draft_pair(left, right):
    if (
        not left
        or len(left) != len(right)
        or left[0]["event"] not in ("inspect-design", "preserve")
    ):
        raise ValueError("Expected a launch design task")
    gained = lost = moved = common = 0
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("event", "id", "position", "prompt_sha256", "before")) or any(
            type(r["win"]) is not bool for r in (a, b)
        ):
            raise ValueError("Mismatched launch drafts")
        moved += a["reply"] != b["reply"]
        gained += b["win"] and not a["win"]
        lost += a["win"] and not b["win"]
        common += a["win"] and b["win"]
    return dict(
        drafts=len(left),
        moved=moved,
        common=common,
        neither=len(left) - gained - lost - common,
        gained=gained,
        lost=lost,
        net=gained - lost,
        two_sided=grades.binomial(gained, lost),
    )


def compare(db, split=PRIMARY, challenger=LEAGUE, reference=BASE):
    """Measure wins gained and lost relative to the reference on the same drafts."""
    if split not in DESIGN:
        raise ValueError("Choose inspect_design or preserve")
    return draft_pair(entries(db, split, reference), entries(db, split, challenger))


def aggregate(field, values):
    a, b, c = values
    if isinstance(a, list):
        return [aggregate(field, group) for group in zip(a, b, c, strict=True)]
    if field in policy.PROB:
        return ((a + b) + c) / 3.0
    return b if b == c else a


def replay_split(db, split):
    roster = scores(db, split)
    field = questions.definition(split).field
    stream = iter(records(db, "answers", split))
    entries_by_name = {}
    alignment = None
    edited = {}
    for player, summary in roster.items():
        rows = list(islice(stream, summary["prompts"]))
        validate(split, player, summary, rows)
        keys = [(r["id"], r["prompt_sha256"], r["before"]) for r in rows]
        if alignment is not None and keys != alignment:
            raise ValueError("Mismatched prompt order")
        alignment = keys
        entries_by_name[player] = rows
        if split in DESIGN:
            for row in rows:
                k = row["reply"]
                if edited.setdefault(k, row["after"]) != row["after"]:
                    raise ValueError("Same edit with different results")
    if next(stream, None) is not None:
        raise ValueError("Extra answer")
    for phase in policy.PHASES:
        name = "gpt-oss/" + phase
        columns = [entries_by_name[p] for p in roster if p.startswith(name + "-")]
        for a, b, c, v in zip(*columns, entries_by_name[name], strict=True):
            want = aggregate(field, [json.loads(q["reply"])[field] for q in (a, b, c)])
            if json.loads(v["reply"])[field] != want:
                raise ValueError("Changed three-seed vote")
    return entries_by_name


def replay(db):
    """Check all packets and votes and compute the preregistered launch contrast."""
    primary = None
    for split in questions.EVENTS:
        values = replay_split(db, split)
        if split == PRIMARY:
            primary = draft_pair(values[BASE], values[LEAGUE])
        del values
    return dict(
        packets=sum(COUNTS["scores"].values()),
        replies=sum(COUNTS["answers"].values()),
        ensembles=3 * sum(x.count for x in questions.EVENTS.values()),
        primary=primary,
    )
