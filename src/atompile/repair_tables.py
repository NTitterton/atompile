"""Play one-tooth counterfactuals from small Arrow tables. No model is needed."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import combination_tables as source
from . import guide, tables
from . import one_tooth_scores as score
from .shim_results import rows
from .snapshot import Snapshot

g, act, q = score.g, score.act, score.q
game, c = q.game, q.c
ROOT = tables.DEFAULT / "one-tooth"
COUNTS = {k: source.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded", "games")}
COUNTS.update(
    repairs={part: 49 * n for part, n in source.COUNTS["games"].items()},
    decisions={mode: len(act.pc.PLAYERS) * act.N for mode in g.MODES},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("one-tooth", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Need the trusted One Tooth manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Wrong repair inventory")
    return db


def feedback(db, part, index):
    """Reveal only the initial 49 observations. No target or revised cost is read."""
    source.request(part, index)
    (row,) = [
        r for batch in db.batches("games", part, offset=index, take=1) for r in batch.to_pylist()
    ]
    if row["id"] != index:
        raise ValueError("Wrong request")
    return source.feedback(row, part)


def submit(probe, action):
    """Map an integer action to a complete string of sixteen physical cuts."""
    return q.encode(g.drawings(probe)[game.integer(action, 49)])


def answer_rows(i, probe, blocked, costs, missed, clipped):
    estimates, illegal = g.guess(probe, blocked)
    seq = g.drawings(probe)
    seen = act.overlap(probe, seq)
    best = int(g.candidates(costs[None], probe.phases)[0])
    if not np.array_equal(costs[seen], estimates[seen]):
        raise ValueError("A revealed cost changed in the answer set")
    for j, word in enumerate(seq):
        yield dict(
            id=i,
            action=j,
            word=q.encode(word),
            tooth=(j - 1) // 3 if j else None,
            rank=(j - 1) % 3 + 1 if j else 0,
            visible=bool(seen[j]),
            illegal=bool(illegal[j]),
            additive=estimates[j].tolist(),
            measured=costs[j].tolist(),
            missed=missed[j].tolist(),
            clipped=clipped[j].tolist(),
            best=j == best,
        )


@dataclass(frozen=True)
class Round:
    index: int
    probe: q.Feedback
    record: dict

    @property
    def costs(self):
        return np.array(self.record["costs"], dtype=np.int64) / self.probe.denom

    @property
    def best(self):
        return int(
            g.candidates(np.array([self.record["costs"]], dtype=np.int64), self.probe.phases)[0]
        )

    def payoff(self, action, load):
        """Designer reward in the training game, before any policy regularization."""
        y = self.costs
        x = y[game.integer(action, 49)]
        return float((y[0].max() - 0.5 * (x.max() + x[game.integer(load, 8)])) / g.SCALE)


def recover(i, probe, blocked, entries):
    if len(entries) != 49:
        raise ValueError("Need the entire repair neighborhood")
    y, m, z = [
        score.integers({k: [row[k] for row in entries]}, k)
        for k in ("measured", "missed", "clipped")
    ]
    if (
        np.any(m < 0)
        or np.any(z < 0)
        or np.any(m > 512)
        or np.any(z > 512)
        or np.any(m + z > probe.phases * c.ANGLES)
    ):
        raise ValueError("Invalid diagnostic counts")
    if list(answer_rows(i, probe, blocked, y, m, z)) != entries:
        raise ValueError("Different physical repair or estimated cost")
    if any(type(t[k]) is not bool for t in entries for k in ("visible", "illegal", "best")):
        raise ValueError("Invalid marker")
    for j, row in enumerate(entries):
        if (
            type(row["id"]) is not int
            or type(row["action"]) is not int
            or row["id"] != i
            or row["action"] != j
            or type(row["rank"]) is not int
            or (j and type(row["tooth"]) is not int)
        ):
            raise ValueError("Changed action number")
    penalty = probe.fine * np.array([r["illegal"] for r in entries])[:, None]
    low = penalty + m * c.MISS**2 + z * c.CLIP**2
    if np.any(y < low) or np.any(y > low + (probe.phases * c.ANGLES - m - z) * c.CLIP**2):
        raise ValueError("Out-of-range measured cost")
    result = dict(
        id=i,
        costs=y.tolist(),
        missed=m.tolist(),
        clipped=z.tolist(),
        illegal=[r["illegal"] for r in entries],
    )
    return Round(i, probe, result)


def play(db, part, index, blocked=None):
    """Open just one round after committing an action."""
    probe = feedback(db, part, index)
    if blocked is None:
        blocked = source.w.exclusions(db)
    z = [
        r
        for batch in db.batches("repairs", part, offset=index * 49, take=49)
        for r in batch.to_pylist()
    ]
    return recover(index, probe, blocked, z)


def rounds(db, part, blocked=None):
    if blocked is None:
        blocked = source.w.exclusions(db)
    records = iter(rows(db, "repairs", part))
    for i, p in enumerate(source.questions(db, part)):
        yield recover(i, p, blocked, list(islice(records, 49)))
    if next(records, None) is not None:
        raise ValueError("Excess repair rows")


def nearest(train):
    if len(train) != len(source.REQUESTS["train"]):
        raise ValueError("Missing training repairs")
    labels = [t.best for t in train]
    order = source.REQUESTS["train"]
    return [
        labels[min((r.distance(x), j) for j, x in enumerate(order) if r.register == x.register)[1]]
        for r in q.TEST
    ]


def decisions(db, obs, blocked, neighbors):
    data = {k: [] for k in act.PLAYERS}
    actions = {}
    for mode in g.MODES:
        iterator = iter(rows(db, "decisions", mode))
        for i in range(act.N):
            for name in act.pc.PLAYERS:
                row = next(iterator, None)
                key = mode + "/" + name
                if (
                    row is None
                    or row["player"] != name
                    or type(row["id"]) is not int
                    or row["id"] != i
                ):
                    raise ValueError("Wrong player order")
                data[key].append(row["logits"])
                actions[i, key] = row
        if next(iterator, None) is not None:
            raise ValueError("Extra decisions")
    picks, rates = act.decode(data, obs, blocked, neighbors)
    for (i, key), row in actions.items():
        if key in act.TESTERS:
            target = picks["testers"][key][i]
            if (
                row["word"] is not None
                or row["action"] is not None
                or type(row["load_index"]) is not int
                or row["load_index"] != target
            ):
                raise ValueError("Different load index")
        elif (
            type(row["action"]) is not int
            or row["action"] != picks["actions"][key][i]
            or row["load_index"] is not None
            or row["word"] != picks["designs"][key][i]
        ):
            raise ValueError("Changed one-tooth decision")
    return picks, rates, data


def grades(db):
    """Reconstruct the entire experiment from Parquet without the text reports."""
    blocked = source.w.exclusions(db)
    train = list(rounds(db, "train", blocked))
    test = list(rounds(db, "test", blocked))
    obs = [u.probe for u in test]
    picks, rates, _ = decisions(db, obs, blocked, nearest(train))
    return score.grade([t.record for t in test], obs, blocked, picks, rates)
