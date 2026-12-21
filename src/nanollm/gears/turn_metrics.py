"""Paired first-choice comparisons on an entire placement menu, retaining failed trials."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import turn_arrays as ta


def cells(rows):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        b = json.loads(r["details"])
        if b["mesh"] != r["mesh"]:
            raise ValueError("Bad gear label")
        groups[(r["mesh"], b["load"], b["pitch"])].append(i)
    return {k: np.asarray(groups[k]) for k in sorted(groups)}


def picks(rows, answers):
    """Order moves by request ID and preserve leading zeros in every code."""
    if not rows or len(answers) != len(rows) or set(answers) != {r["id"] for r in rows}:
        raise ValueError("Expected one unique choice per request")
    return np.asarray([ta.CODES.index(answers[r["id"]]) for r in rows])


def resample(groups, n, rng):
    if not groups or n <= 0:
        raise ValueError("Need strata and at least one draw")
    draws = np.concatenate([rng.choice(v, (n, len(v))) for v in groups.values()], axis=1)
    return draws.astype(np.int32)


def choices(game, idx):
    if (
        idx.shape != (len(game),)
        or idx.dtype.kind not in "iu"
        or (idx < 0).any()
        or (idx >= ta.N).any()
    ):
        raise ValueError("Wrong number or range of actions")
    return np.arange(len(game)), idx


def average(v):
    return float(np.mean(v)) if np.size(v) else None


def counts(x):
    return np.bincount(x.sum(-1).ravel(), minlength=x.shape[-1] + 1).tolist()


def baseline(game, *, allowed=None):
    """Expected outcome of choosing one random action. No fractional successes are observed."""
    p = game.passed
    credit = game.delivery.mean(-1)
    n = len(game)
    if allowed is not None:
        if (
            allowed.shape != p.shape[:2]
            or allowed.dtype != bool
            or not allowed.any(-1).all()
            or np.ptp(allowed.sum(-1)) != 0
        ):
            raise ValueError("Each request needs the same positive number of legal actions")
        p = p[allowed].reshape(n, -1, p.shape[-1])
        credit = credit[allowed].reshape(n, -1)
    good = p.all(-1)
    top = credit.argmax(-1)
    oracle = credit.max(-1)
    viable = good.any(-1)
    return dict(
        requests=n,
        actions=p.shape[1],
        conditions=p.shape[-1],
        possible=int(viable.sum()),
        any_pass=int(p.any((-1, -2)).sum()),
        none=int((~p.any((-1, -2))).sum()),
        possible_per_request=np.bincount(good.sum(-1)).tolist(),
        best_pass_count=np.bincount(p.sum(-1).max(-1), minlength=p.shape[-1] + 1).tolist(),
        uniform=dict(
            delivery=float(credit.mean()),
            expected_perfect=float(good.sum() / p.shape[1]),
            expected_passes=float(p.sum() / p.shape[1]),
        ),
        oracle=dict(
            delivery=float(oracle.mean()),
            perfect=int(good[np.arange(n), top].sum()),
            passes=int(p[np.arange(n), top].sum()),
        ),
        pass_first_oracle=dict(
            delivery=float(
                np.where(viable, np.where(good, credit, -np.inf).max(-1), oracle).mean()
            ),
            perfect=int(viable.sum()),
        ),
    )


@dataclass
class Panel:
    """Use the same resampled requests for all comparisons in a panel."""

    game: ta.Game
    groups: dict
    draws: np.ndarray
    percentiles: tuple
    work: dict

    @classmethod
    def create(cls, game, cfg, *, work=None):
        groups = cells(game.questions)
        values = {} if work is None else work
        if any(
            x.shape != game.passed.shape or not np.isfinite(x[game.passed]).all()
            for x in values.values()
        ):
            raise ValueError("Missing energy reading on a pass")
        sample = resample(groups, cfg["draws"], np.random.default_rng(cfg["seed"]))
        return cls(game, groups, sample, tuple(cfg["percentiles"]), values)

    def metric(self, v, *, interval=False):
        if v.shape != (len(self.game),) or not np.isfinite(v).all():
            raise ValueError("Expected a finite number per request")
        result = dict(
            requests=float(v.mean()),
            cells=float(np.mean([v[i].mean() for i in self.groups.values()])),
        )
        if interval:
            # Process a few draws at a time, also for the complete 960-question panel.
            chunks = np.array_split(self.draws, max(1, len(self.draws) // 256))
            means = np.concatenate([v[rows].mean(1) for rows in chunks])
            result["interval"] = np.percentile(means, self.percentiles).tolist()
        return result

    def outcome(self, idx):
        take = choices(self.game, idx)
        return self.game.passed[take], self.game.delivery[take]

    def summary(self, idx):
        p, y = self.outcome(idx)
        top, n = Counter(ta.CODES[i] for i in idx).most_common(1)[0]
        return dict(
            requests=len(idx),
            distinct=len(set(idx.tolist())),
            mode=top,
            frequency=n,
            passed=int(p.sum()),
            perfect=int(p.all(-1).sum()),
            pass_distribution=counts(p),
            delivery=self.metric(y.mean(-1)),
            perfect_fraction=self.metric(p.all(-1).astype(float)),
            worst=average(y.min(-1)),
            conditional=average(y[p]),
            utility=average(ta.utility(y)),
            by_condition=p.sum(0).tolist(),
        )

    def compare(self, left, right, *, interval=True):
        a, x = self.outcome(left)
        b, y = self.outcome(right)
        pa, pb = a.all(-1), b.all(-1)
        both = a & b

        def energy(data):
            lo = data[choices(self.game, left)][both]
            hi = data[choices(self.game, right)][both]
            return dict(left=average(lo), right=average(hi), delta=average(lo - hi))

        # Exact additive split of the difference in mean credited delivery.
        samples = x.size
        part = dict(
            joint=float((x - y)[both].sum() / samples),
            gained=float(x[a & ~b].sum() / samples),
            lost=float(-y[b & ~a].sum() / samples),
        )
        delta = self.metric((x - y).mean(-1), interval=interval)
        if abs(delta["requests"] - sum(part.values())) > 1e-12:
            raise ValueError("Does not recover total delivery")
        return dict(
            n=len(left),
            same_code=int(np.count_nonzero(left == right)),
            delivery=delta,
            contributions=part,
            perfect=dict(
                delta=int(pa.sum()) - int(pb.sum()),
                gained=int((pa & ~pb).sum()),
                lost=int((pb & ~pa).sum()),
                fraction=self.metric(pa.astype(float) - pb, interval=interval),
            ),
            cases=dict(
                common=int(both.sum()),
                gained=int((a & ~b).sum()),
                lost=int((b & ~a).sum()),
                delivery=energy(self.game.delivery),
                **{k: energy(v) for k, v in self.work.items()},
            ),
        )
