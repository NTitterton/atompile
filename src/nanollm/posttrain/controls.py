"""Call-matched random, fixed ranking and context-removal controls for design policies."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache

import numpy as np

from .continuation import MACHINES
from .moving_arena import game_for
from .score import mean


@cache
def max_pmf(n, k):
    """Probability that the ith smallest value is greatest in k draws without replacement."""
    if not 1 <= k <= n:
        raise ValueError("Need enough distinct actions")
    total = math.comb(n, k)
    return np.array([math.comb(i, k - 1) / total for i in range(n)])


def random_k(utility, feasible, k):
    n = len(utility)
    if len(feasible) != n:
        raise ValueError("Unaligned actions")
    return (
        float(np.sort(utility) @ max_pmf(n, k)),
        1.0 - math.comb(n - int(np.sum(feasible)), k) / math.comb(n, k),
    )


def rank_controls(rows):
    """Learn a context-blind priority list from training-only utility and label counts."""
    nominal = defaultdict(Counter)
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row.split != "train":
            raise ValueError("Only training prompts may fit a baseline")
        if row.task not in MACHINES:
            continue
        game = game_for(row)
        if row.actions != game.actions or row.answer != game.teacher:
            raise ValueError("Training payoff table changed")
        nominal[row.task][row.answer] += 1
        for code, value in zip(row.actions, game.robust, strict=True):
            scores[row.task][code].append(value)
    return {
        task: dict(
            frequency=sorted(values, key=lambda key: (-nominal[task][key], key)),
            fixed=sorted(values, key=lambda key: (-mean(values[key]), key)),
        )
        for task, values in scores.items()
    }


def aggregate(records):
    if not records:
        raise ValueError("No data")
    keys = list(records[0])
    return {k: mean([r[k] for r in records]) for k in keys}


@dataclass
class Group:
    examples: list
    actions: tuple
    values: np.ndarray
    feasible: np.ndarray
    rule: np.ndarray
    teachers: np.ndarray
    first: dict
    k: int

    @classmethod
    def make(cls, rows, ranks, k):
        games = [game_for(row) for row in rows]
        actions = games[0].actions
        if len(actions) < k or any(
            g.actions != actions or r.actions != actions or g.teacher != r.answer
            for g, r in zip(games, rows, strict=True)
        ):
            raise ValueError("Need compatible games within a single geometry")
        first = {}
        for key, ranking in ranks.items():
            eligible = [a for a in ranking if a in actions]
            eligible.extend(sorted(set(actions) - set(eligible)))
            first[key] = np.array([actions.index(a) for a in eligible[:k]])
        return cls(
            rows,
            actions,
            np.stack([g.robust for g in games]),
            np.stack([g.feasible.all(axis=1) for g in games]),
            np.array([g.baseline for g in games]),
            np.array([actions.index(g.teacher) for g in games]),
            first,
            k,
        )

    def controls(self):
        u = self.values
        ok = self.feasible
        i = np.arange(len(self.examples))
        expected = [random_k(row, valid, self.k) for row, valid in zip(u, ok, strict=True)]
        report = dict(
            solvable=mean(ok.any(1)),
            random=mean(u),
            random_k=mean([m[0] for m in expected]),
            random_feasible=mean(ok),
            random_feasible_k=mean([m[1] for m in expected]),
            rule=mean(u[i, self.rule]),
            teacher=mean(u[i, self.teachers]),
            rule_feasible=mean(ok[i, self.rule]),
            teacher_feasible=mean(ok[i, self.teachers]),
            oracle=mean(u.max(1)),
        )
        for name, picks in self.first.items():
            report[name] = mean(u[:, picks[0]])
            report[name + "_k"] = mean(u[:, picks].max(1))
            report[name + "_feasible"] = mean(ok[:, picks[0]])
            report[name + "_feasible_k"] = mean(ok[:, picks].any(1))
        return report

    def policy(self, predictions):
        ids = []
        for ex in self.examples:
            record = predictions[ex.id]
            picks = record["moves"][: self.k]
            if (
                ex.task != record["task"]
                or record["group"] != ex.group
                or record["answer"] != ex.answer
                or len(set(picks)) != self.k
            ):
                raise ValueError("Misaligned evaluation predictions")
            ids.append([self.actions.index(x) for x in picks])
        ids = np.asarray(ids)
        i = np.arange(len(ids))
        choices = ids[:, 0]
        u = self.values
        ok = self.feasible
        greedy = u[i, choices]
        if not np.allclose(
            greedy, [predictions[e.id]["utility"] for e in self.examples], atol=1e-6
        ):
            raise ValueError("Policy score no longer matches the simulator")
        # Randomly permute the offered actions among briefs for this same gear
        # pair or shaft. The exact expectation is a matrix product, with no
        # Monte Carlo error or matching across incompatible geometries.
        freq = np.bincount(choices, minlength=len(self.actions)) / len(choices)
        shuffled = mean(u.mean(axis=0) @ freq)
        # Average the best of each ranked slate across all the other briefs.
        # A complete Cartesian pairing includes the original row, as in a random permutation.
        unique, counts = np.unique(np.sort(ids, axis=1), axis=0, return_counts=True)
        best_k = u[i[:, None], ids].max(axis=1)
        shuffled_k = float(u[:, unique].max(axis=-1).mean(axis=0) @ (counts / len(ids)))
        return dict(
            greedy=mean(greedy),
            verified_k=mean(best_k),
            feasible=mean(ok[i, choices]),
            feasible_k=mean(ok[i[:, None], ids].any(axis=1)),
            unique_actions=int(np.count_nonzero(freq)),
            most_frequent_fraction=float(freq.max()),
            shuffled=shuffled,
            shuffled_k=shuffled_k,
            context_gain=mean(greedy) - shuffled,
            context_gain_k=mean(best_k) - shuffled_k,
        )


class Controls:
    def __init__(self, train, heldout, k=5):
        self.k = k
        self.ranks = rank_controls(train)
        self.groups = {}
        sets = defaultdict(list)
        used = {r.group for r in train}
        for ex in heldout:
            if ex.group in used or ex.split not in ("validation", "test"):
                raise ValueError("A control cannot train and evaluate on the same group")
            if ex.task in MACHINES:
                sets[(ex.task, ex.group)].append(ex)
        if set(name for name, _ in sets) != set(self.ranks):
            raise ValueError("Missing evaluation family")
        for (task, group), rows in sets.items():
            self.groups.setdefault(task, {})[group] = Group.make(rows, self.ranks[task], k)

    def baselines(self):
        return dict(
            k=self.k,
            priority={
                t: {k: ranking[: self.k] for k, ranking in v.items()} for t, v in self.ranks.items()
            },
            tasks={
                task: aggregate([g.controls() for g in values.values()])
                for task, values in self.groups.items()
            },
        )

    def score(self, records):
        predictions = {r["id"]: r for r in records}
        if len(predictions) != len(records):
            raise ValueError("Duplicate observation")
        results = {}
        for task, groups in self.groups.items():
            group = {name: g.policy(predictions) for name, g in groups.items()}
            results[task] = dict(summary=aggregate(list(group.values())), groups=group)
        return results
