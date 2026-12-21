"""Evaluate both gear experiments with their own physics and common policy metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from .encode import ACTION_ID
from .moving_arena import game_for
from .score import Evaluation, Outcome, mean


class Benchmark:
    """Keep the pre-registered comparison score intact and add the free-follower test."""

    def __init__(self, rows, selection):
        if (
            set(selection) != {"gear", "drive", "bearing", "science"}
            or min(selection.values()) <= 0
            or not np.isclose(sum(selection.values()), 1.0)
            or not rows
            or len({e.id for e in rows}) != len(rows)
        ):
            raise ValueError("Invalid selection or repeated evaluation input")
        self.rows = rows
        self.selection = selection
        self.static = [i for i, e in enumerate(rows) if e.task != "drive"]
        self.drive = [i for i, e in enumerate(rows) if e.task == "drive"]
        if not self.drive or not self.static:
            raise ValueError("Expected both machine screens")
        weights = {k: v / (1 - selection["drive"]) for k, v in selection.items() if k != "drive"}
        self.reference = Evaluation([rows[i] for i in self.static], weights)
        # Score a second, separate gear population with the same aggregation
        # rule. Its 36-scenario payoff matrix comes from the inertial experiment.
        moving = self.moving = Evaluation([], {"gear": 1.0})
        for j, i in enumerate(self.drive):
            ex = rows[i]
            game = game_for(ex)
            if ex.actions != game.actions or ex.answer != game.teacher:
                raise ValueError("Moving simulator and frozen briefs disagree")
            moving.rows.append(replace(ex, task="gear"))
            moving.index["gear"].append(j)
            moving.games[j] = Outcome(
                np.array([ACTION_ID[a] for a in game.actions]),
                game.robust,
                game.nominal.copy(),
                game.scenario.min(axis=1),
                game.feasible.all(axis=1),
                game.baseline,
            )

    def summarize(self, logits, other, *, predictions=False):
        if logits.shape[0] != len(self.rows) or other.shape != (len(self.rows),):
            raise ValueError("Wrong prediction count")
        if not (torch.isfinite(logits).all() and torch.isfinite(other).all()):
            raise ValueError("Non-finite model prediction")
        stats, primary = self.reference.summarize(
            logits[self.static], other[self.static], predictions=predictions
        )
        secondary, moving = self.moving.summarize(
            logits[self.drive], other[self.drive], predictions=predictions
        )
        stats["components"]["drive"] = secondary["components"]["gear"]
        stats["tasks"]["drive"] = secondary["tasks"]["gear"]
        stats["score"] = sum(w * stats["components"][k] for k, w in self.selection.items())
        stats["moving_groups"] = secondary["groups"]
        if not predictions:
            return stats, []
        records = {x["id"]: x for x in primary}
        for row in moving:
            row["task"] = "drive"
            records[row["id"]] = row
        outputs = [records[e.id] for e in self.rows]
        # Distinguish an impossible brief from a policy's inability to solve one.
        for name in ("drive", "gear", "bearing"):
            available = [r for r in outputs if r["task"] == name and r["contains_feasible"]]
            item = stats["tasks"][name]
            item["solvable_count"] = len(available)
            for k in (
                "feasible",
                "feasible5",
                "rule_feasible",
                "random_feasible",
                "teacher_feasible",
            ):
                item[k + "_given_solvable"] = mean([r[k] for r in available]) if available else None
        return stats, outputs
