"""Run all Regrow players in lockstep. Keep computation separate from selection.

A policy is shown only one observation at a time. Reuse an exact match of the
full query across players. Generate and charge each player's own menu, even
when several players can use the same calculation. Evaluation and replay
share the same deterministic scheduler.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from atompile.fetch import digest

from . import regrow as r

m = r.m
START = "2dd9d4ce00d908315213bfa68920a52892784b17d1ae52c5872e1a7cefc34b56"


def setup():
    plan = r.frozen(START)
    skip = r.exclusions()
    if (len(skip.shapes), len(skip.trades)) != (plan["excluded_shapes"], plan["excluded_trades"]):
        raise ValueError("Different training exclusions")
    return plan, skip


def trials(plan):
    return {
        k + "." + name: m.Trajectory(k, name, plan["starts"][k], plan["initial"][k]["spring_A2"])
        for k in m.STARTS
        for name in m.ALL
    }


@dataclass
class Cache:
    offers: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    groups: list = field(default_factory=list)

    def record(self):
        return dict(queries=self.predictions, batches=self.groups)

    def obtain(self, round_no, requests, players):
        """Never pass any structure indices, history or ground truth into inference."""
        need = {}
        for obs in requests:
            key = m.question(obs)
            if key not in self.predictions:
                need.setdefault(key, obs)
        if not need:
            return
        raw = players(round_no, list(need.values()))
        for (key, obs), answer in zip(need.items(), raw, strict=True):
            m.choices(obs, answer)
            self.predictions[key] = answer
        self.groups.append(dict(turn=round_no, questions=list(need)))

    def accounts(self, lineup):
        count = Counter()
        for x in lineup.values():
            k = x.summary()
            count.update({j: v for j, v in k.items() if type(v) is int and j != "pair_mDa"})
        physical = dict(
            parent_solves=len(self.offers),
            candidate_solves=len(self.answers),
            prompts=len(self.predictions),
            tokens=sum(a["tokens"] for a in self.predictions.values()),
        )
        saved = {k: count[k] - v for k, v in physical.items()}
        if min(saved.values()) < 0 or count["candidate_solves"] + count["unused"] != m.BUDGET * len(
            lineup
        ):
            raise ValueError("Invalid budget")
        return dict(charged=dict(count), computed=physical, saved=saved)


def play_round(lineup, turn, plan, skip, cache, rules, players, offer, measure):
    active = []
    for trial in lineup.values():
        if trial.closed:
            continue
        if trial.key not in cache.offers:
            cache.offers[trial.key] = offer(trial.body, trial.seen, skip)
        menu = cache.offers[trial.key]
        if not trial.steps and menu != plan["initial"][trial.start]:
            raise ValueError("Opening menu differs")
        skip.check(trial.body, menu)
        obs = trial.options(menu)
        if obs is None:
            trial.advance(menu, None, [])
        else:
            active.append((trial, menu, obs))
    cache.obtain(turn, [obs for t, _, obs in active if t.policy in m.MODELS], players)
    pending = []
    for t, menu, obs in active:
        z = cache.predictions[m.question(obs)] if t.policy in m.MODELS else None
        d = m.decide(t.policy, obs, rules, z)
        pending.append((t, menu, d))
    # The choices for all active trajectories are fixed before the first solve.
    for t, menu, d in pending:
        results = []
        for ch in d["letters"]:
            k = menu["options"][m.drawings.action(ch)]["carbon_sha256"]
            if k not in cache.answers:
                cache.answers[k] = measure(t.body, menu, ch)
            results.append(cache.answers[k])
        t.advance(menu, d, results)


def finish(lineup, cache):
    distinct = {}
    for t in lineup.values():
        k = t.body["carbon_sha256"]
        existing = distinct.setdefault(k, dict(source=t.start, body=t.body, policies=[]))
        if existing["body"] != t.body or existing["source"] != t.start:
            raise ValueError("Inconsistent carbon identity")
        existing["policies"].append(t.policy)
    return dict(
        cost=cache.accounts(lineup),
        paths={k: t.summary() for k, t in lineup.items()},
        finalists=distinct,
    )


def play(plan, skip, players, *, offer=r.offer, measure=r.measure, progress=None):
    cache = Cache()
    lineup = trials(plan)
    rules = m.Registered(plan["ridge"])
    for turn in range(1, m.BUDGET + 1):
        if all(t.closed for t in lineup.values()):
            break
        play_round(lineup, turn, plan, skip, cache, rules, players, offer, measure)
        if progress is not None:
            progress(turn, cache)
    history = dict(**cache.record(), paths={k: t.steps for k, t in lineup.items()})
    return history, finish(lineup, cache)


def source():
    return dict(opening=START, simulation=digest(Path(__file__)), specification=r.PIN)


def saved(history):
    def reader(turn, obs):
        return [history["queries"][m.question(x)] for x in obs]

    return reader


def replay(history):
    """Regenerate every menu and spring result. Keep only the original model logits."""
    plan, skip = setup()
    other, report = play(plan, skip, saved(history), progress=progress)
    if r.c.encode(history) != r.c.encode(other):
        raise ValueError("Different Regrow history")
    return report


def progress(turn, cache):
    print(
        "turn",
        turn,
        "unique menus",
        len(cache.offers),
        "prompts",
        len(cache.predictions),
        "solves",
        len(cache.answers),
        flush=True,
    )
