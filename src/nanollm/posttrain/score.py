"""Scoring and controls. The trainer never receives validation targets as input."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .arena import game_for
from .encode import ACTION_ID, ACTIONS

MACHINES = ("gear", "bearing")


def family(task):
    return task if task in MACHINES else "science"


def mean(array):
    values = np.asarray(array)
    if not np.isfinite(values).all() or not values.size:
        raise ValueError("Empty or non-finite evaluation")
    return float(values.mean())


@dataclass
class Outcome:
    legal: np.ndarray
    robust: np.ndarray
    nominal: np.ndarray
    worst: np.ndarray
    feasible: np.ndarray
    central: int

    @classmethod
    def for_example(cls, example):
        table = game_for(example)
        if example.actions != table.actions or example.answer != table.teacher:
            raise ValueError("Game semantics changed after freezing the brief")
        return cls(
            np.array([ACTION_ID[a] for a in table.actions]),
            table.robust,
            table.nominal.copy(),
            table.scenario.min(axis=1),
            table.feasible.all(axis=1),
            table.baseline,
        )


class Evaluation:
    def __init__(self, rows, mixture):
        self.rows = rows
        self.index = defaultdict(list)
        self.games = {}
        for i, ex in enumerate(rows):
            self.index[ex.task].append(i)
            if ex.task in MACHINES:
                self.games[i] = Outcome.for_example(ex)
        self.mixture = mixture
        if not np.isclose(sum(mixture.values()), 1.0):
            raise ValueError("Score weights must sum to one")

    def summarize(self, logits, other, *, predictions=False):
        scores = {}
        tasks = {}
        groups = {}
        outputs = []
        correct = np.zeros(len(self.rows))
        nll = np.zeros(len(self.rows))
        allowed_mass = np.zeros(len(self.rows))
        free_nll = np.zeros(len(self.rows))
        numbers = torch.as_tensor(logits).float().cpu()
        other = torch.as_tensor(other).float().cpu()
        if numbers.shape != (len(self.rows), len(ACTIONS)) or not torch.isfinite(numbers).all():
            raise ValueError("Invalid projected logits")
        full_log_z = torch.logaddexp(numbers.logsumexp(-1), other).numpy()
        raw = numbers.numpy()
        statistics = defaultdict(lambda: defaultdict(list))
        for i, ex in enumerate(self.rows):
            game = self.games.get(i)
            legal = game.legal if game else np.array([ACTION_ID[a] for a in ex.actions])
            ranked = np.argsort(-raw[i, legal], kind="stable")
            choice = int(ranked[0])
            answer = ex.actions.index(ex.answer)
            top = ranked[:5]
            correct[i] = int(choice == answer)
            z = float(np.logaddexp.reduce(raw[i, legal].astype(float)))
            nll[i] = z - raw[i, legal[answer]]
            free_nll[i] = full_log_z[i] - raw[i, legal[answer]]
            allowed_mass[i] = min(1.0, np.exp(z - full_log_z[i]))
            if predictions:
                outputs.append(
                    dict(
                        id=ex.id,
                        task=ex.task,
                        group=ex.group,
                        answer=ex.answer,
                        moves=[ex.actions[j] for j in top],
                        probabilities=[float(np.exp(raw[i, legal[j]] - z)) for j in top],
                        legal_mass=float(allowed_mass[i]),
                    )
                )
            if game is None:
                continue
            v, ok = game.robust, game.feasible
            attributes = dict(
                utility=v[choice],
                nominal=game.nominal[choice],
                worst=game.worst[choice],
                feasible=ok[choice],
                contains_feasible=ok.any(),
                oracle=v.max(),
                regret=v.max() - v[choice],
                optimal=np.isclose(v[choice], v.max(), atol=1e-8, rtol=0),
                verified5=v[top].max(),
                feasible5=ok[top].any(),
                random=mean(v),
                random_feasible=mean(ok),
                rule=v[game.central],
                rule_feasible=ok[game.central],
                teacher=v[answer],
                teacher_feasible=ok[answer],
                better_than_rule=v[choice] > v[game.central] + 1e-8,
                worse_than_rule=v[choice] < v[game.central] - 1e-8,
            )
            if predictions:
                outputs[-1].update({key: float(value) for key, value in attributes.items()})
            for key, value in attributes.items():
                statistics[(ex.task, ex.group)][key].append(value)
        chemistry = []
        for task, indexes in sorted(self.index.items()):
            metrics = tasks[task] = dict(
                count=len(indexes),
                accuracy=mean(correct[indexes]),
                nll=mean(nll[indexes]),
                full_nll=mean(free_nll[indexes]),
                legal_mass=mean(allowed_mass[indexes]),
                random_accuracy=mean([1 / len(self.rows[i].actions) for i in indexes]),
            )
            if task not in MACHINES:
                chemistry.append(metrics["accuracy"])
                continue
            buckets = []
            for (key, group), values in statistics.items():
                if key != task:
                    continue
                results = {k: mean(v) for k, v in values.items()}
                groups[group] = dict(count=len(values["utility"]), **results)
                buckets.append(results)
            for attr in buckets[0]:
                metrics[attr] = mean([g[attr] for g in buckets])
            scores[task] = (1 + metrics["utility"]) / 2
        if chemistry:
            scores["science"] = mean(chemistry)
        if set(scores) != set(self.mixture):
            raise ValueError("Evaluation must include all and only the configured tasks")
        score = sum(w * scores[k] for k, w in self.mixture.items())
        return dict(score=score, components=scores, tasks=tasks, groups=groups), outputs
