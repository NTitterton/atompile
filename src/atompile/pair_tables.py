"""Play Pair Trial on CPU. The inputs, simulator answers and submissions are separate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import combination_tables as source
from . import guide, tables
from . import pair_results as score
from .shim_results import rows
from .snapshot import Snapshot

g, m = score.g, score.m
q, K, W = g.q, g.KNOWN, g.ACTIONS
ROOT = tables.DEFAULT / "pair-trial"
COUNTS = {k: source.COUNTS[k] for k in ("rotors", "edits", "layouts", "excluded", "games")}
COUNTS.update(
    trials={part: W * n for part, n in source.COUNTS["games"].items()},
    checks=source.COUNTS["games"],
    decisions={"test": m.N * len(m.PLAYERS)},
)


def evidence(root=ROOT, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get("pair-trial", {}).get("manifest")
    if type(sha256) is not str or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Supply a trusted Pair Trial digest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Unexpected Pair Trial inventory")
    return db


def question(part, i, p, blocked):
    row = source.question(part, i, p)
    del row["physical"], row["ranked"]
    est, _ = g.guess(p, blocked)
    idx = g.choose(est[:K], g.catalog(p.draft)[:K])
    row.update(
        prompt=g.prompt(source.request(part, i), p, est),
        incumbent=idx,
        word=q.encode(g.catalog(p.draft)[idx]),
        cost=est[idx].tolist(),
    )
    return row


def unpack(part, i, row, blocked):
    probe = q.Feedback.unpack({k: row[k] for k in ("draft", "phases", "costs")})
    if question(part, i, probe, blocked) != row:
        raise ValueError("Incorrect draft, probe, or prompt")
    return probe


def read(db, name, part, start, n):
    group = [v for batch in db.batches(name, part, offset=start, take=n) for v in batch.to_pylist()]
    if len(group) != n:
        raise ValueError("Incomplete table slice")
    return group


def observe(db, part, i, blocked=None):
    """Read only the released question and geometric balance constraints."""
    source.request(part, i)
    if blocked is None:
        blocked = source.w.exclusions(db)
    (row,) = read(db, "games", part, i, 1)
    return unpack(part, i, row, blocked)


def submit(probe, action):
    """Return the proposed physical drawing, with actions numbered 0 through 431."""
    idx = g.order(probe)[1][q.game.integer(action, W)]
    return q.encode(g.catalog(probe.draft)[K + idx])


def proof(i, actual, illegal, missed, clipped):
    exceptions = []
    for j, t in zip(*np.nonzero(missed[:K] + clipped[:K]), strict=True):
        exceptions.append([int(j), int(t), int(missed[j, t]), int(clipped[j, t])])
    return dict(
        id=i,
        exceptions=exceptions,
        sha256=score.stamp(np.column_stack((actual, illegal, missed, clipped))),
    )


def answers(i, p, blocked, outcomes):
    actual, banned, missing, capped = outcomes
    expected, illegal = g.guess(p, blocked)
    if not np.array_equal(illegal, banned) or not np.array_equal(actual[:K], expected[:K]):
        raise ValueError("Inconsistent incumbent or balance charges")
    seq = g.catalog(p.draft)
    _, perm = g.order(p)
    for action, j in enumerate(perm + K):
        yield dict(
            id=i,
            action=action,
            start=action // 27,
            code=10 + action % 27,
            word=q.encode(seq[j]),
            physical=int(j - K),
            illegal=bool(illegal[j]),
            additive=expected[j].tolist(),
            measured=actual[j].tolist(),
            missed=missing[j].tolist(),
            clipped=capped[j].tolist(),
        )


@dataclass(frozen=True)
class Round:
    index: int
    probe: q.Feedback
    incumbent: int
    outcomes: tuple

    @property
    def baseline(self):
        return q.encode(g.catalog(self.probe.draft)[self.incumbent])

    def play(self, action, load):
        position = g.order(self.probe)[1][q.game.integer(action, W)] + K
        t = q.game.integer(load, 8)
        actual = self.outcomes[0]
        start = actual[self.incumbent].max()
        trial = actual[position]
        gain = max(0, int(start - trial.max()))
        bonus = min(gain, int(trial.max() - trial[t]))
        den = self.probe.denom
        word = submit(self.probe, action)
        value = (gain + 0.5 * bonus) / (g.SCALE * den)
        return dict(
            proposal=word,
            accepted=gain > 0,
            installed=word if gain > 0 else self.baseline,
            incumbent=float(start / den),
            trial=float(trial.max() / den),
            gain=gain / den,
            cost=float((start - gain) / den),
            designer=value,
            tester=-value,
        )

    def best_trial(self):
        order = K + g.order(self.probe)[1]
        return g.choose(self.outcomes[0][order], g.catalog(self.probe.draft)[order])


def recover(i, p, blocked, entries, check):
    if len(entries) != W or len(check["exceptions"]) > K * 8:
        raise ValueError("Expected the neighborhood for one request")
    estimated, banned = g.guess(p, blocked)
    seq = g.catalog(p.draft)
    seen = g.choose(estimated[:K], seq[:K])
    idx = K + g.order(p)[1]
    actual = estimated.copy()
    missed = np.zeros_like(actual)
    clipped = np.zeros_like(actual)
    for j, t, x, y in check["exceptions"]:
        q.game.integer(j, K)
        q.game.integer(t, 8)
        missed[j, t] = q.game.integer(x, p.phases * g.c.ANGLES + 1)
        clipped[j, t] = q.game.integer(y, p.phases * g.c.ANGLES + 1)
    for matrix, key in zip(
        (actual, missed, clipped), ("measured", "missed", "clipped"), strict=True
    ):
        values = np.asarray([r[key] for r in entries])
        if values.shape != (W, 8) or values.dtype.kind != "i" or values.min() < 0:
            raise ValueError("Expected eight integer values per measurement")
        matrix[idx] = values
    n = p.phases * g.c.ANGLES
    if np.any(missed > n) or np.any(clipped > n) or np.any(missed + clipped > n):
        raise ValueError("Wrong measurement counts")
    lo = banned[:, None] * p.fine + missed * g.c.MISS**2 + clipped * g.c.CLIP**2
    if np.any(actual < lo) or np.any(actual > lo + (n - missed - clipped) * g.c.CLIP**2):
        raise ValueError("Impossible angular costs")
    outcome = actual, banned, missed, clipped
    if proof(i, *outcome) != check or list(answers(i, p, blocked, outcome)) != entries:
        raise ValueError("Different scores, actions or geometry")
    for v in outcome:
        v.flags.writeable = False
    return Round(i, p, seen, outcome)


def trial(db, part, i, blocked=None):
    """Open all outcomes for one game, after choosing a trial."""
    if blocked is None:
        blocked = source.w.exclusions(db)
    p = observe(db, part, i, blocked)
    (check,) = read(db, "checks", part, i, 1)
    return recover(i, p, blocked, read(db, "trials", part, i * W, W), check)


def rounds(db, part, blocked=None):
    if blocked is None:
        blocked = source.w.exclusions(db)
    tests = iter(rows(db, "trials", part))
    for i, row, check in zip(
        range(COUNTS["games"][part]), rows(db, "games", part), rows(db, "checks", part), strict=True
    ):
        obs = unpack(part, i, row, blocked)
        yield recover(i, obs, blocked, list(islice(tests, W)), check)
    if next(tests, None) is not None:
        raise ValueError("Excess trial rows")


def library(train, blocked):
    if len(train) != 1024 or [r.index for r in train] != list(range(1024)):
        raise ValueError("Need 1024 ordered training games")
    drafts = [r.probe.draft for r in train]
    delta = np.stack([r.outcomes[0][K:] - g.guess(r.probe, blocked)[0][K:] for r in train])
    return source.REQUESTS["train"], drafts, delta


def decisions(db, test, blocked, ref):
    if len(test) != m.N or [r.index for r in test] != list(range(m.N)):
        raise ValueError("Incomplete sequence of test games")
    scores = {name: np.empty((m.N, m.width(name)), dtype="<f4") for name in m.PLAYERS}
    records = list(rows(db, "decisions", "test"))
    for i in range(m.N):
        for j, k in enumerate(m.PLAYERS):
            row = records[i * len(m.PLAYERS) + j]
            if row["id"] != i or row["player"] != k or len(row["logits"]) != m.width(k):
                raise ValueError("Different player, game or vocabulary")
            scores[k][i] = row["logits"]
    picks, rates = m.decode(scores, [r.probe for r in test], blocked, ref)
    if records != list(submissions(picks, scores)):
        raise ValueError("Changed decisions")
    return picks, rates, scores


def submissions(picks, scores):
    for i in range(m.N):
        for name in m.PLAYERS:
            attack = name in m.a.TESTERS
            yield dict(
                id=i,
                player=name,
                logits=scores[name][i].tolist(),
                word=None if attack else picks["words"][name][i],
                action=None if attack else picks["actions"][name][i],
                load_index=picks["testers"][name][i] if attack else None,
            )


def grades(db):
    blocked = source.w.exclusions(db)
    ref = library(list(rounds(db, "train", blocked)), blocked)
    test = list(rounds(db, "test", blocked))
    picks, rates, _ = decisions(db, test, blocked, ref)
    measured = [score.measure(r.index, r.probe, r.outcomes, picks) for r in test]
    return score.grade(measured, [r.probe for r in test], blocked, picks, rates)
