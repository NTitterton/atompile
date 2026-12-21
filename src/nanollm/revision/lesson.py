"""Score improvements over the shared incumbent. No history gets additional weight."""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
import torch

from nanollm.posttrain.encode import ACTION_ID, ACTIONS
from nanollm.posttrain.mix import Mix
from nanollm.posttrain.validity import invalid_nll

from .episode import TASK, State
from .questions import STEPS


class RevisionMix(Mix):
    def weights(self, mixture):
        if mixture != {"drive": 1.0} or {e.task for e in self.rows} != {TASK}:
            raise ValueError("Only moving revisions enter this experiment")
        return torch.ones(len(self), device=self.device)


def games(rows, parents):
    """Reconstruct every training example from the simulator and audit its history."""
    table = {ex.id: ex for ex in parents}
    if len(parents) != len(table):
        raise ValueError("Repeated parent")
    by_parent = defaultdict(dict)
    result = []
    for ex in rows:
        state = State.read(ex, table)
        trajectory = by_parent[state.parent.id]
        step = len(state.codes)
        if step in trajectory:
            raise ValueError("Repeated position in trajectory")
        trajectory[step] = state
        result.append(state.game())
    if set(by_parent) != set(table):
        raise ValueError("Unexpected coverage of revision prompts")
    for history in by_parent.values():
        if set(history) != set(STEPS) or any(
            state.visible != history[4].visible or state.codes != history[4].codes[:step]
            for step, state in history.items()
        ):
            raise ValueError("Missing or branched history")
    return result


@torch.no_grad()
def ranks(rows, scores, other, count=5):
    # The test interface provides only the prompt and menu, with no oracle label.
    allowed = torch.zeros((len(rows), len(ACTIONS)), dtype=torch.bool)
    for i, row in enumerate(rows):
        allowed[i, [ACTION_ID[k] for k in row.actions]] = True
    allowed = allowed.to(scores.device)
    if (
        scores.shape != allowed.shape
        or other.shape != (len(rows),)
        or not 1 <= count <= int(allowed.sum(dim=1).min())
        or not torch.isfinite(scores).all()
        or not torch.isfinite(other).all()
    ):
        raise ValueError("Invalid ranking logits or set of legal actions")
    legal = scores.masked_fill(~allowed, -torch.inf)
    best = legal.argsort(descending=True, stable=True, dim=1)[:, :count].tolist()
    mass = (-invalid_nll(scores, other, allowed)).exp().tolist()
    confidence = legal.softmax(dim=1).max(dim=1).values.tolist()
    return [
        dict(id=ex.id, actions=[ACTIONS[k] for k in keys], legal_mass=m, probability=p)
        for ex, keys, m, p in zip(rows, best, mass, confidence, strict=True)
    ]


class Score:
    def __init__(self, rows, parents):
        if any(e.split != "validation" or not json.loads(e.details)["visible"] for e in rows):
            raise ValueError("All validation histories must contain measurements")
        population = Counter(e.object for e in rows)
        if not population or len(set(population.values())) != 1:
            raise ValueError("Unbalanced held-out meshes")
        self.rows = rows
        self.games = games(rows, parents)

    def summarize(self, scores, other, predictions=False):
        chosen = ranks(self.rows, scores, other, 1)
        by_length = defaultdict(list)
        for ex, game, pick in zip(self.rows, self.games, chosen, strict=True):
            info = json.loads(ex.details)
            step = len(info["codes"])
            move = pick["actions"][0]
            i = game.actions.index(move)
            pick.update(
                parent=info["parent"],
                history=step,
                mesh=ex.object,
                incumbent=float(game.incumbent),
                proposal=float(game.utility[i]),
                best=float(game.robust[i]),
                correct=move == ex.answer,
            )
            by_length[step].append(pick["best"])
        if set(by_length) != set(STEPS):
            raise ValueError("Missing revision length")
        result = dict(
            score=float(np.mean([row["best"] for row in chosen])),
            components={
                **{f"after_{k + 1}": float(np.mean(by_length[k])) for k in STEPS},
                "improved": float(np.mean([r["best"] > r["incumbent"] for r in chosen])),
                "accuracy": float(np.mean([r["correct"] for r in chosen])),
                "legal_mass": float(np.mean([r["legal_mass"] for r in chosen])),
            },
            rows=len(chosen),
        )
        return result, chosen if predictions else None
