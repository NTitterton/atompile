"""Portable two-cut games and five-load scores. Questions are independent of outcomes.

In a coarse trial one applied drawing can occur in several transfer games.
Mask bit zero belongs to the first start. Failed launches never earn credit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import brake_design as d
from . import brake_players as p
from . import brake_scores as scores
from . import cut_prompt as prompt
from . import load_tables as joined
from . import tooth_recipe

NAME = "five-brakes"
DIRECTORY = joined.root(NAME)
EVAL = ("test", "repeat")
UNIT = d.s.N * d.SCALE
ACTIONS = d.ACTIONS
PLANS = dict(
    rules="rules-five-brake-design",
    encoding="rules-brake-players",
    service="rules-five-loads",
    limits="rules-cut-loads",
    recipe="tooth-recipe",
    earlier="cold-ring-screen",
    original="cut-loads",
    nominal="cut-finals",
    history="tooth-motion",
    controls="brake-controls",
    plan="brake-drawings",
    train="brake-training",
    tasks="brake-tasks",
    tokens="brake-tokens",
    fit="brake-fit",
    votes="brake-players",
    test="brake-test",
    repeat="brake-rims",
    results="brake-results",
    selection="brake-selection",
    fine="brake-refined",
    direct="brake-finals",
)


def sizes(refined, entries):
    if (
        type(refined) is not int
        or refined not in (25, 26)
        or type(entries) is not int
        or entries not in (1, 2)
    ):
        raise ValueError("Check 24 search candidates, the learned proposal and the reference")
    return dict(
        rotors=dict(geometry=2),
        cuts=dict(geometry=1),
        starts=dict(settings=128),
        questions=dict(d.SIZES),
        games=dict(d.SIZES),
        trials=dict(d.DRAWINGS),
        readouts={k: n * len(p.names()) for k, n in d.SIZES.items()},
        moves={k: d.SIZES[k] * 29 for k in EVAL},
        refinements=dict(search=refined * 2),
        launches=dict(reference=1280, final=1280 * entries),
        plans=dict(settings=len(PLANS)),
    )


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = joined.guide.read()["editions"].get(NAME, {}).get("manifest")
    if not joined.valid(sha256):
        raise ValueError("Supply a trusted Five Brakes manifest")
    db = joined.Snapshot(root, sha256=sha256)
    n = db.counts.get("refinements", {}).get("search", 0)
    k = db.counts.get("launches", {}).get("final", 0)
    if db.counts != sizes(n // 2, k // 1280):
        raise ValueError("Wrong launch or game counts")
    return db


def geometry(db):
    (rec,) = joined.rows(db, "cuts", "geometry")
    if set(rec) != {"sha256", "content"} or rec["sha256"] != tooth_recipe.PIN:
        raise ValueError("Different tooth recipe")
    return tooth_recipe.from_tables(db, tooth_recipe.parse(rec["content"].encode()))


def panel(split):
    if not isinstance(split, str) or split not in d.SIZES:
        raise ValueError("Choose train, test or repeat")
    return d.SIZES[split]


def starts():
    for i, (opening, drive, state) in enumerate(d.loads.CODE):
        yield dict(start=i, opening=opening, drive=drive, condition=state)


def question(split, i, draft, encoding):
    x, y = d.holes(draft)
    body, markers = p.question(draft, encoding)
    return dict(
        id=prompt.ident(split, i),
        drawing=draft,
        x=x,
        y=y,
        designer=prompt.instructions(draft),
        inspector=prompt.instructions(draft, True),
        prompt=body,
        markers=markers,
    )


def questions(db, split="test"):
    """Read just the prompt table, with no dependency on a score table."""
    n = panel(split)
    for i, row in zip(range(n), joined.rows(db, "questions", split), strict=True):
        x, y = prompt.holes(row["drawing"])
        if (
            row["id"] != prompt.ident(split, i)
            or (row["x"], row["y"]) != (x, y)
            or row["designer"] != prompt.instructions(row["drawing"])
            or row["inspector"] != prompt.instructions(row["drawing"], True)
            or type(row["prompt"]) is not str
            or not row["prompt"]
            or len(row["markers"]) != 16
            or len(set(row["markers"])) != 16
        ):
            raise ValueError("Changed pair of sites or question")
        yield row


def screen(word, r):
    """Each energy triple covers all five loads on a single robust start."""
    d.s.number(word)
    mask = r.robust
    return dict(
        drawing=word,
        pass_masks=[f"{v:032x}" for v in r.masks],
        starts=[i for i in range(128) if mask >> i & 1],
        sums_micro_eV=r.sums.tolist(),
        trace=r.trace,
        openings=r.totals(),
        robust=mask.bit_count(),
        credit=sum(r.totals()),
    )


def recover(row):
    masks = row["pass_masks"]
    codes = row["sums_micro_eV"]
    if (
        type(masks) is not list
        or len(masks) != 5
        or any(
            type(v) is not str or len(v) != 32 or set(v) - set("0123456789abcdef") for v in masks
        )
        or type(codes) is not list
        or len(codes) > 128
        or any(
            type(t) is not list
            or len(t) != 3
            or any(type(v) is not int or not 0 <= v <= 405 * d.SCALE for v in t)
            for t in codes
        )
    ):
        raise ValueError("Expected five masks and energy triples")
    r = scores.Result(
        tuple(int(m, 16) for m in masks),
        np.asarray(codes, dtype=np.int64).reshape(-1, 3),
        row["trace"],
    )
    if d.encode(screen(row["drawing"], r)) != d.encode(row):
        raise ValueError("Scores or start order differ from the energies")
    return r


def trials(db, split="test"):
    """Yield one oriented wheel with 128 grades, in first appearance order."""
    panel(split)
    for _, r in zip(range(d.DRAWINGS[split]), joined.rows(db, "trials", split), strict=True):
        yield r["drawing"], recover(r)


def payoff(split, i, draft, rows):
    values = [rows[word] for word in d.choices(draft)]
    return dict(
        id=prompt.ident(split, i),
        drawing=draft,
        openings=[r.totals() for r in values],
        robust=[r.robust.bit_count() for r in values],
    )


@dataclass(frozen=True)
class Game:
    """One simultaneous move by the designer and the inspector. No model is needed."""

    id: str
    drawing: str
    openings: tuple
    robust: tuple

    def __post_init__(self):
        d.holes(self.drawing)
        if (
            type(self.openings) is not tuple
            or type(self.robust) is not tuple
            or len(self.openings) != 16
            or len(self.robust) != 16
        ):
            raise ValueError("Need all 16 completions")
        for v, count in zip(self.openings, self.robust, strict=True):
            if (
                type(v) is not tuple
                or len(v) != 16
                or type(count) is not int
                or not 0 <= count <= 128
                or any(type(q) is not int or not 0 <= q <= p.DIVISOR for q in v)
                or sum((q + d.SCALE - 1) // d.SCALE for q in v) > count
            ):
                raise ValueError("Impossible start totals")

    def play(self, code, opening):
        if (
            type(code) is not str
            or code not in d.ACTIONS
            or type(opening) is not int
            or not 0 <= opening < 16
        ):
            raise ValueError("Choose two cut digits and one opening from 0 through 15")
        j = d.ACTIONS.index(code)
        earned = sum(self.openings[j])
        all_totals = [sum(row) for row in self.openings]
        losses = [
            max(row[k] for row in self.openings) - amount
            for k, amount in enumerate(self.openings[j])
        ]
        return dict(
            id=self.id,
            word=d.complete(self.drawing, code),
            robust=self.robust[j],
            credit=earned,
            score=earned / UNIT,
            rank=1 + sum(v > earned for v in all_totals),
            gap=(max(all_totals) - earned) / UNIT,
            opening=opening,
            local=self.openings[j][opening] / p.DIVISOR,
            regret=losses[opening] / p.DIVISOR,
            worst=max(losses) / p.DIVISOR,
        )


def games(db, split="train"):
    """Open only a requested split. Use questions() to submit a blind answer."""
    n = panel(split)
    for i, r in zip(range(n), joined.rows(db, "games", split), strict=True):
        if r["id"] != prompt.ident(split, i):
            raise ValueError("Unexpected game order")
        yield Game(r["id"], r["drawing"], tuple(map(tuple, r["openings"])), tuple(r["robust"]))


def readout(split, scores_by_player):
    n = panel(split)
    if set(scores_by_player) != set(p.names()) or any(
        v.shape != (n, 32)
        or v.dtype != np.float32
        or not np.isfinite(v).all()
        or np.max(np.abs(v)) > 1e4
        for v in scores_by_player.values()
    ):
        raise ValueError("Expected 16 digit pairs per model per drawing")
    for i in range(n):
        for k in p.names():
            yield dict(id=prompt.ident(split, i), player=k, logits=scores_by_player[k][i].tolist())


def recover_readout(db, split):
    out = {k: np.empty((panel(split), 32), np.float32) for k in p.names()}
    expected = ((prompt.ident(split, i), i, k) for i in range(panel(split)) for k in p.names())
    for (key, i, k), row in zip(expected, joined.rows(db, "readouts", split), strict=True):
        data = row["logits"]
        if (
            row["player"] != k
            or row["id"] != key
            or type(data) is not list
            or len(data) != 32
            or any(type(v) is not float or not -1e4 <= v <= 1e4 for v in data)
        ):
            raise ValueError("Wrong model, digit order or number of scores")
        out[k][i] = data
        if data != out[k][i].tolist():
            raise ValueError("Readouts are not exact binary32")
    return out


def moves(doc, split):
    if split not in EVAL:
        raise ValueError("No decisions in training")
    for i in range(panel(split)):
        key = prompt.ident(split, i)
        for role, table, n in (("designer", "votes", 17), ("inspector", "challenges", 12)):
            probs = doc["probabilities"][split][role]
            actions = doc[table][split]
            if (
                len(actions) != n
                or set(actions) - set(probs)
                != ({"constant", "position", "local", "zero"} if n == 17 else set())
                or set(probs) - set(actions)
            ):
                raise ValueError("Unexpected players")
            for player in sorted(actions):
                a = actions[player][i]
                digit = d.ACTIONS.index(a) if role == "designer" else a
                values = probs[player][i] if player in probs else []
                if (
                    type(digit) is not int
                    or not 0 <= digit < 16
                    or player in probs
                    and (
                        len(values) != 16
                        or any(type(x) is not int or not 0 <= x <= p.SCALE for x in values)
                        or abs(sum(values) - p.SCALE) > 8
                        or values.index(max(values)) != digit
                    )
                ):
                    raise ValueError("Inconsistent decision")
                yield dict(
                    id=key,
                    role=role,
                    player=player,
                    marker=digit,
                    answer=str(a),
                    probabilities=values,
                )


def replay(db):
    """Check every score and movement from the supplied tables on CPU."""
    from . import brake_replay

    return brake_replay.run(db)
