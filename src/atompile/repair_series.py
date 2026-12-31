"""Whole-path exclusion sets and an interactive three-try, one-cut repair environment."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import cut_candidates as previous
from . import repair_centering as ctr
from .fetch import digest

model = previous.m
g = previous.game
s = g.screen
RULES = Path("configs/three-repairs.json")
PIN = "09e00a5e37113b6284e25eaa30c3c2bc00897fde626db3fbd15efe97a3028320"
PLAN = Path("reports/three-repairs-plan.json")
FIT = Path("reports/centered-fit.json")
N = 128
SEED = 260105281
RANDOM = 260105282
ROUNDS = (1, 2, 3)
STAGES = (0, *ROUNDS)
ESTIMATES = ("neighbors", "table", "fixed", "random")
MODEL = ("original", "recenter", "supervised", "uniform", "league")
POLICIES = (*ESTIMATES, *MODEL)
REPLAY = ("neighbors", "original", "league")
PAIRS = (
    ("league", "original"),
    ("league", "neighbors"),
    ("league", "recenter"),
    ("league", "supervised"),
    ("league", "uniform"),
    ("neighbors", "fixed"),
)


def settings():
    if RULES.is_symlink() or digest(RULES) != PIN:
        raise ValueError("Changed repeated repair file")
    cfg = json.loads(RULES.read_bytes())
    if (
        cfg["version"] != "three-repairs-1"
        or cfg["new"] != N
        or cfg["edits"] != len(ROUNDS)
        or cfg["draw_seed"] != SEED
        or cfg["random_seed"] != RANDOM
        or cfg["starts"] != s.N
        or cfg["choices"] != g.ACTIONS
        or cfg["minimum_distance"] != 2 * len(ROUNDS) + 1
        or cfg["load_pN_nm"] != 925
        or cfg["step_fs"] != 20
        or cfg["refine_fs"] != [5, 1.25]
        or cfg["direct_index"] != 0
        or tuple(cfg["direct_methods"]) != REPLAY
        or tuple(cfg["methods"]) != POLICIES
        or tuple(cfg["primary"]) != PAIRS[0]
        or tuple(map(tuple, cfg["controls"])) != PAIRS[1:]
        or cfg["seeds"] != list(ctr.m.SEEDS)
        or cfg["correction_limit"] != 0.5
    ):
        raise ValueError("Different rounds, roles, names or launch schedule")
    for file, expected in cfg["sources"].items():
        path = Path(file)
        if path.is_symlink() or digest(path) != expected:
            raise ValueError("Changed repeated repair input " + file)
    return cfg


def nominal(round_id, ballot=False, raw=False):
    if type(round_id) is not int or round_id not in (ROUNDS if ballot else STAGES):
        raise ValueError("Invalid stage for this kind of proposal")
    kind = "choices" if ballot else "starts"
    return Path(f"reports/three-repairs-{kind}-{round_id}.json" + (".gz" if raw else ""))


@dataclass(frozen=True)
class Exclusions:
    classes: frozenset[str]
    unbalanced: frozenset[int]

    def valid(self, word):
        return s.number(word) not in self.unbalanced and previous.cycle(word) not in self.classes


def excludes(ledger, old, panel, ranking, blocked):
    earlier = previous.previous(ledger, old, panel["drafts"])
    if (
        len(earlier) != ranking["prior_words"]
        or g.stamp(sorted(earlier)) != ranking["prior"]
        or g.stamp(sorted(map(int, blocked))) != ranking["blocked"]
    ):
        raise ValueError("Different previous trials or balance filter")
    groups = {previous.cycle(w) for w in earlier}
    if len(groups) != ranking["rotations"]:
        raise ValueError("Different count of previous rotation classes")
    for key in previous.ARMS:
        for name in previous.words(ranking, key):
            group = previous.cycle(name)
            if group in groups:
                raise ValueError("Expected disjoint previous search lists")
            groups.add(group)
    return Exclusions(frozenset(groups), frozenset(map(int, blocked)))


def overlaps(keys, candidate):
    """Every two bits encode one cut. Clear one differing position at a time."""
    if (
        keys.dtype != np.uint32
        or keys.ndim != 1
        or type(candidate) is not int
        or not 0 <= candidate <= 2**32 - 1
    ):
        raise ValueError("Expected the previous cycle orientations and one 32-bit candidate")
    diff = keys ^ np.uint32(candidate)
    bits = (diff | (diff >> 1)) & np.uint32(0x55555555)
    for _ in range(2 * len(ROUNDS)):
        bits &= bits - np.uint32(1)
    return bool(np.any(bits == 0))


def draw(excluded):
    rng = random.Random(SEED)
    words = []
    used = np.empty(16 * N, dtype=np.uint32)
    denied = Counter(overlap=0, exclusion=0)
    while len(words) < N:
        if sum(denied.values()) > 500_000:
            raise ValueError("Too few eligible drafts")
        k = rng.getrandbits(32)
        n = len(words) * 16
        if overlaps(used[:n], k):
            denied["overlap"] += 1
            continue
        w = s.name(k)
        if not all(excluded.valid(q) for q in g.edits(w)):
            denied["exclusion"] += 1
            continue
        used[n : n + 16] = g.spins(w)
        words.append(w)
    return dict(
        version="three-repairs-plan-1",
        rules=PIN,
        seed=SEED,
        rounds=len(ROUNDS),
        previous=len(excluded.classes),
        removed=len(excluded.unbalanced),
        history=g.stamp(sorted(excluded.classes)),
        balance=g.stamp(sorted(excluded.unbalanced)),
        process=digest(Path(__file__)),
        rejected=dict(denied),
        drafts=words,
    )


def table_order(word, table):
    score = []
    for j in range(g.ACTIONS):
        i, b = g.action(word, j)
        a = int(word[i])
        mass = table["total"][i][a][b]
        count = table["count"][i][a][b]
        score.append(Fraction(mass, count))
    ranking = sorted(range(g.ACTIONS), key=lambda j: -score[j])
    if ranking[0] != g.suggest(table, word):
        raise ValueError("Different top position for original table")
    return ranking


def random_order(index, attempt):
    if (
        type(index) is not int
        or index not in range(N)
        or type(attempt) is not int
        or attempt not in ROUNDS
    ):
        raise ValueError("Invalid random policy request")
    result = list(range(g.ACTIONS))
    random.Random(RANDOM + 3 * index + attempt - 1).shuffle(result)
    return result


def descending(scores):
    if len(scores) != g.ACTIONS or not np.isfinite(scores).all():
        raise ValueError("Need a score for every substitution")
    return sorted(range(g.ACTIONS), key=lambda j: -scores[j])


@dataclass(frozen=True)
class Route:
    """Only this policy's own attempts determine its next options."""

    draft: str
    current: str
    tried: tuple[str | None, ...] = ()

    def __post_init__(self):
        s.number(self.draft)
        s.number(self.current)
        if self.current not in (self.draft, *self.tried) or len(self.tried) > len(ROUNDS):
            raise ValueError("Unknown installed drawing or exhausted route")
        seen = {self.draft}
        for name in self.tried:
            if name is not None:
                s.number(name)
                if name in seen:
                    raise ValueError("Duplicate drawing in one path")
                seen.add(name)

    def propose(self, order, excluded, *, fixed=False):
        if (
            len(self.tried) >= len(ROUNDS)
            or any(type(k) is not int for k in order)
            or sorted(order) != list(range(g.ACTIONS))
            or type(fixed) is not bool
        ):
            raise ValueError("Invalid turn or action ordering")
        names = g.edits(self.current)[1:]
        allowed = [
            w != self.draft
            and w not in self.tried
            and (not fixed or self.draft[k // 3] == self.current[k // 3])
            and excluded.valid(w)
            for k, w in enumerate(names)
        ]
        j = next((k for k in order if allowed[k]), None)
        return dict(
            parent=self.current,
            eligible=f"{sum(int(v) << k for k, v in enumerate(allowed)):012x}",
            action=j,
            target=None if j is None else names[j],
        )

    def apply(self, row, seen):
        j = row["action"]
        target = row["target"]
        if (
            row["parent"] != self.current
            or (j is None and (target is not None or row["eligible"] != "0" * 12))
            or (
                j is not None
                and (
                    type(j) is not int
                    or not 0 <= j < g.ACTIONS
                    or not int(row["eligible"], 16) & (1 << j)
                    or g.edits(self.current)[1 + j] != target
                )
            )
        ):
            raise ValueError("Foreign proposal or illegal edit")
        before = seen[self.current].passed
        after = before if target is None else seen[target].passed
        win = after.bit_count() > before.bit_count()
        return Route(self.draft, target if win else self.current, (*self.tried, target)), dict(
            gain=(after & ~before).bit_count(),
            loss=(before & ~after).bit_count(),
            accepted=win,
            starts=max(before.bit_count(), after.bit_count()),
        )


def conditions():
    study = previous.study
    weights = json.loads(study.DEV.read_bytes())["weights"]["neighbors"]
    rule = model.Prior(model.LOCAL, tuple(weights))
    return rule, json.loads(study.TRAINING.read_bytes())["table"]


def new_paths(drafts):
    if type(drafts) is not list or len(set(drafts)) != len(drafts) or len(drafts) != N:
        raise ValueError("Need distinct, ordered starts")
    return {k: [Route(w, w) for w in drafts] for k in POLICIES}


def queries(paths, cache):
    return sorted({r.current for k in MODEL for r in paths[k]} - set(cache))


def propose(paths, excluded, predictions, attempt, rule, table):
    if (
        set(paths) != set(POLICIES)
        or type(attempt) is not int
        or attempt not in ROUNDS
        or queries(paths, predictions)
    ):
        raise ValueError("Unexpected players, round or missing inputs")
    starts = [r.draft for r in paths["neighbors"]]
    if any(
        [r.draft for r in group] != starts or any(len(r.tried) != attempt - 1 for r in group)
        for group in paths.values()
    ):
        raise ValueError("Wrong trajectory, position or attempt")
    orders = {}
    for k in ("neighbors", "fixed"):
        words = starts if k == "fixed" else [r.current for r in paths[k]]
        orders[k] = [descending(row) for row in rule.scores(words)]
    orders["table"] = [table_order(r.current, table) for r in paths["table"]]
    orders["random"] = [random_order(i, attempt) for i, _ in enumerate(starts)]
    for k in MODEL:
        orders[k] = [predictions[r.current][k] for r in paths[k]]
    return {
        k: [
            r.propose(order, excluded, fixed=k == "fixed")
            for r, order in zip(paths[k], orders[k], strict=True)
        ]
        for k in POLICIES
    }


def advance(paths, decisions, seen):
    if set(paths) != set(POLICIES) or set(decisions) != set(POLICIES):
        raise ValueError("Missing submitted choices")
    updated = {}
    records = {}
    for k in POLICIES:
        updated[k] = []
        records[k] = []
        for r, item in zip(paths[k], decisions[k], strict=True):
            nxt, stats = r.apply(item, seen)
            updated[k].append(nxt)
            records[k].append(dict(**item, **stats, installed=nxt.current))
    return updated, records


def needed(decisions, seen):
    proposals = {item["target"] for items in decisions.values() for item in items}
    return sorted(proposals - {None} - set(seen))


def readings(words, rows):
    if words != sorted(set(words)) or len(rows) != len(words):
        raise ValueError("Expected each new drawing exactly once")
    out = {}
    for name, row in zip(words, rows, strict=True):
        s.number(name)
        if type(row) is not list or len(row) != 2 or row[0] != name:
            raise ValueError("Different drawing order")
        out[name] = s.Outcome.unpack(row[1])
    return out
