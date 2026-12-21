"""Run complete assemblies on common physical challenges. Cache exact matches only."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from atompile.fetch import atomic_json
from nanollm.gears.tournament import fingerprint
from nanollm.posttrain.arena import duel

from . import space
from .policy import log_policy
from .teachers import load


@dataclass
class Arena:
    domain: object
    cfg: dict
    workers: object

    def evaluate(self, role, specs, indices, designs, *, epoch=0):
        """Evaluate all candidates, with one run per distinct program and condition."""
        if len(indices) != len(set(indices)):
            raise ValueError("Repeated request in batch")
        work = []
        blocks = []
        for i, moves in zip(indices, designs, strict=True):
            req = specs[i]
            cases = space.stresses(self.cfg, req, role, int(i), epoch)
            n = len(cases)
            table = {}
            keys = []
            for p in moves:
                key = tuple(p)
                if key not in table:
                    table[key] = len(work)
                    work.extend(
                        (req, p, case, self.cfg[role]["pitches"], self.cfg[role]["dt"])
                        for case in cases
                    )
                keys.append(table[key])
            if not keys:
                raise ValueError("No complete proposal")
            blocks.append((i, req, cases, n, keys, moves))
        metrics = list(self.workers.map(self.domain.measure, work))
        output = []
        for i, req, cases, n, keys, moves in blocks:
            attempts = []
            for j, program in zip(keys, moves, strict=True):
                trial = metrics[j : j + n]
                if len(trial) != n or not all(np.isfinite(r["utility"]) for r in trial):
                    raise ValueError("Missing or nonfinite score")
                attempts.append(
                    dict(program=list(program), utility=space.robustness(trial), outcomes=trial)
                )
            output.append(
                dict(index=int(i), request=req.record(), conditions=cases, attempts=attempts)
            )
        return output

    def contest(self, pool, ids, current, rivals, epoch, path, identity):
        codes = torch.cat([current, rivals], dim=1).tolist()
        indices = ids.tolist()
        recipe = dict(inputs=identity, epoch=epoch, indices=indices, proposals=codes)
        key = fingerprint(recipe)
        if path.exists():
            data = load(path)
            rows = data["episodes"]
            if key != data["key"] or fingerprint(rows) != data["sha256"]:
                raise ValueError("Changed physical match on restart")
        else:
            rows = self.evaluate("play", pool.request, indices, codes, epoch=epoch)
            atomic_json(path, dict(key=key, episodes=rows, sha256=fingerprint(rows)))
        rewards = np.array([[p["utility"] for p in row["attempts"]] for row in rows])
        if rewards.shape != (len(ids), 2 * current.shape[1]) or not np.isfinite(rewards).all():
            raise ValueError("Invalid joint rewards")
        left, right = np.split(rewards, 2, axis=1)
        reward = duel(left, right)[0]
        return (
            torch.as_tensor(reward, device=ids.device, dtype=torch.float32),
            float(left.mean()),
            float(right.mean()),
        )


def describe(rows):
    """One program per request, all failed cases retained."""
    if not rows:
        raise ValueError("No measurements")
    programs = [r["attempts"][0] for r in rows]
    outcomes = [s for p in programs for s in p["outcomes"]]
    good = [s for s in outcomes if s["accurate"]]
    useful = sum(s["delivery_fraction"] if s["admissible"] else 0.0 for s in outcomes)
    values = [p["utility"] for p in programs]
    return dict(
        count=len(rows),
        score=float(np.mean(values)),
        conditions=len(outcomes),
        completed=sum(s["status"] == "completed" for s in outcomes),
        states=dict(Counter(s["status"] for s in outcomes)),
        pass_count=sum(s["admissible"] for s in outcomes),
        all_pass=sum(all(s["admissible"] for s in p["outcomes"]) for p in programs),
        accurate=len(good),
        delivery_on_accurate=float(np.mean([s["delivery_fraction"] for s in good]))
        if good
        else None,
        delivery_with_pass_credit=float(useful / len(outcomes)),
        changed_teeth=sum(any(p["program"][:2]) for p in programs),
        assemblies=len({tuple(p["program"]) for p in programs}),
    )


def summary(rows):
    pairs = defaultdict(list)
    for row in rows:
        if len(row["attempts"]) != 1:
            raise ValueError("Selection needs one candidate per request")
        pairs[row["request"]["window"]["pair"]].append(row)
    by_pair = {k: describe(v) for k, v in pairs.items()}
    return dict(
        **describe(rows), components={k: r["score"] for k, r in by_pair.items()}, pairs=by_pair
    )


class Benchmark:
    def __init__(self, arena, pool):
        self.arena, self.pool = arena, pool
        if pool.role != "validation":
            raise ValueError("Only validation determines checkpoint selection")
        self.cache = {}

    def summarize(self, logits, other, *, predictions=True):
        if not predictions or not torch.isfinite(other).all() or not torch.isfinite(logits).all():
            raise ValueError("Invalid joint model validation")
        pool = self.pool
        moves = log_policy(logits, pool.fields, pool.allowed).argmax(-1).tolist()
        if len(moves) != len(pool):
            raise ValueError("Mismatched requests")
        missing = [i for i, m in enumerate(moves) if (i, tuple(m)) not in self.cache]
        if missing:
            results = self.arena.evaluate(
                pool.role, pool.request, missing, [[moves[i]] for i in missing]
            )
            for i, row in zip(missing, results, strict=True):
                self.cache[i, tuple(moves[i])] = row
        rows = [self.cache[i, tuple(m)] for i, m in enumerate(moves)]
        return summary(rows), rows
