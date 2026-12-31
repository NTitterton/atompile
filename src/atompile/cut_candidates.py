"""Propose complete drawings using only the earlier signed single-edit measurements."""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import cut_order as order
from . import neighbor_panels as study
from .fetch import digest

m = study.model
game = study.game
s = study.screen
PIN = "35ba398a727194a1ab26ebe913d9d34dd60cc62c603fe5d8386d708b8d711ade"
SPEC = Path("configs/cut-order.json")
PLAN = Path("reports/cut-candidates.json")
SELECTION = Path("reports/cut-order.json")
RAW = SELECTION.with_name(SELECTION.name + ".gz")
ARMS = ("neighbors", "singles", "random")
FINAL = (*ARMS, "neighbors_unfiltered")
SEED = 260104281
COUNT = 2048
KEEP = 64
WIDTH = dict(screen=128, refine=16)
PREVIOUS = "2121011122020131"
THRESHOLD = 118
LIMIT = 2_000_000


def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Changed ring protocol")
    cfg = json.loads(SPEC.read_bytes())
    if (
        cfg["version"] != "cut-order-1"
        or tuple(cfg["arms"]) != ARMS
        or tuple(cfg["proposals"]) != FINAL
        or cfg["primary"] != ARMS[0]
        or cfg["random_seed"] != SEED
        or cfg["budget"] != [COUNT, KEEP, 1]
        or cfg["initial"] != 20
        or cfg["refine"] != [5, 1.25]
        or cfg["starts"] != s.N
        or cfg["groups"] != list(WIDTH.values())
        or cfg["sites"] != 16
        or cfg["choices"] != 4
        or cfg["previous"] != PREVIOUS
        or cfg["threshold"] != THRESHOLD
        or cfg["weight_scale"] != m.SCALE
        or cfg["neighbors"] != [1, 2]
    ):
        raise ValueError("Inconsistent ring budget or objective")
    for path, expected in cfg["sources"].items():
        file = Path(path)
        if file.is_symlink() or digest(file) != expected:
            raise ValueError("Changed ring source " + path)
    return cfg


def cycle(word):
    """Identify an orientation class without changing the word that gets tested."""
    s.number(word)
    return min(word[i:] + word[:i] for i in range(16))


def previous(words, old, fresh):
    if len(words) != 6656 or len(set(words)) != 6656 or PREVIOUS not in words:
        raise ValueError("Unexpected motion-search ledger")
    if (
        tuple(len(old[k]) for k in game.PARTS) != (game.TRAIN, game.NEW, game.DEMO)
        or not set(old["example"]) <= set(words)
        or len(fresh) != study.DRAWS
    ):
        raise ValueError("Unexpected repair drawing counts")
    drafts = [w for k in game.PARTS for w in old[k]] + fresh
    if len(set(drafts)) != len(drafts):
        raise ValueError("Repeated repair drawing")
    history = set(words)
    for w in drafts:
        history.update(game.edits(w))
    return history


def random_words():
    rng = random.Random(SEED)
    while True:
        yield None, s.name(rng.getrandbits(32))


def accept(stream, seen, blocked, n=COUNT):
    """Keep the first occurrence of each eligible rotation class per method."""
    if type(n) is not int or not 1 <= n <= COUNT:
        raise ValueError("Unexpected search budget")
    reject = Counter(balance=0, prior=0, repeat=0)
    kept = set()
    rows = []
    for rank, (score, w) in enumerate(itertools.islice(stream, n + 100_000), 1):
        group = cycle(w)
        if s.number(w) in blocked:
            reject["balance"] += 1
        elif group in seen:
            reject["prior"] += 1
        elif group in kept:
            reject["repeat"] += 1
        else:
            rows.append([w, score, rank])
            kept.add(group)
            if len(rows) == n:
                return dict(rows=rows, rejections=dict(reject), considered=rank)
    raise ValueError("Not enough unique eligible drawings")


def collect(fit, seen, blocked):
    """Use the generator for selection and the original dense design to check scores."""
    if fit is None:
        return accept(random_words(), seen, blocked)
    ring = order.Ring(order.terms(fit))
    result = accept(ring.ranked(), seen, blocked)
    words, scores, ranks = zip(*result["rows"], strict=True)
    direct = m.design(words, fit.offsets) @ np.asarray(fit.weights, dtype=np.int64)
    if (
        list(scores) != direct.tolist()
        or list(zip(scores, words, strict=True))
        != sorted(zip(scores, words, strict=True), key=lambda row: (-row[0], row[1]))
        or any(a >= b for a, b in itertools.pairwise(ranks))
    ):
        raise ValueError("Different fitted values, order or ranks")
    return result


def prepare(history, blocked, weights):
    if len(blocked) != 17619 or set(weights) != set(study.OFFSETS):
        raise ValueError("Missing balance exclusions or fitted rules")
    classes = {cycle(w) for w in history}
    groups = {}
    for key in ARMS:
        fit = None if key == "random" else m.Prior(study.OFFSETS[key], tuple(weights[key]))
        groups[key] = collect(fit, classes, blocked)
    sets = {k: {cycle(row[0]) for row in g["rows"]} for k, g in groups.items()}
    return dict(
        version="cut-candidates-1",
        rules=PIN,
        seed=SEED,
        source=digest(Path(__file__)),
        ranking=digest(Path(order.__file__)),
        prior_words=len(history),
        rotations=len(classes),
        prior=game.stamp(sorted(history)),
        blocked=game.stamp(sorted(map(int, blocked))),
        excluded_classes=game.stamp(sorted(classes)),
        common={a + "." + b: len(sets[a] & sets[b]) for a, b in itertools.combinations(ARMS, 2)},
        arms=groups,
    )


def words(plan, key):
    if key not in ARMS or plan["rules"] != PIN:
        raise ValueError("Different ring population")
    items = [w for w, _, _ in plan["arms"][key]["rows"]]
    if len(items) != COUNT or len(set(items)) != COUNT:
        raise ValueError("Changed budget or repeated drawing")
    return items


def read(names, data, kind):
    if (
        kind not in WIDTH
        or type(data) is not list
        or len(data) != len(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Need one block in the requested order")
    width = 1 if kind == "screen" else 2
    result = {}
    for name, row in zip(names, data, strict=True):
        s.number(name)
        if not isinstance(row, list) or len(row) != 1 + width or row[0] != name:
            raise ValueError("Wrong drawing, order or step count")
        result[name] = [s.Outcome.unpack(v) for v in row[1:]]
    return result


def select(pool):
    """Fix the short list by measured behavior alone, independent of the ranking score."""
    if len(pool) != COUNT or any(len(v) != 1 for v in pool.values()):
        raise ValueError("Complete the first step before selecting the fine set")
    return s.order(pool)["joint"][:KEEP]


def summarize(pool):
    """Describe counts at equal budgets. Do not treat selected designs as independent samples."""
    if not pool or len({len(v) for v in pool.values()}) != 1:
        raise ValueError("Expected the same number of resolutions")
    keys = s.order(pool)["joint"]
    stats = {word: s.summaries(v) for word, v in pool.items()}
    counts = Counter(v["joint"] for v in stats.values())
    return dict(
        n=len(keys),
        steps=len(pool[keys[0]]),
        winner=keys[0],
        winning=stats[keys[0]],
        histogram=[[k, counts[k]] for k in sorted(counts)],
        passes=sum(v["joint"] for v in stats.values()),
        tied=counts[stats[keys[0]]["joint"]],
        above_previous=sum(v["joint"] > THRESHOLD for v in stats.values()),
        best_seen=[
            [i, max(stats[w]["joint"] for w in list(pool)[:i])]
            for i in sorted({1, 8, 64, len(pool)})
            if i <= len(pool)
        ],
    )


def compare(plan, data):
    if set(data) != set(ARMS) or set(plan["arms"]) != set(ARMS):
        raise ValueError("Different search arms")
    reports = {}
    proposals = {}
    readings = {}
    for key in ARMS:
        if set(data[key]) != set(WIDTH):
            raise ValueError("Missing a search step")
        names = words(plan, key)
        base = read(names, data[key]["screen"], "screen")
        chosen = select(base)
        fine = read(chosen, data[key]["refine"], "refine")
        combined = {w: base[w] + fine[w] for w in chosen}
        # The same orientation can occur in multiple arms. Require the same measurements.
        for family in (base, fine):
            for word, rows in family.items():
                if readings.setdefault((word, len(rows)), rows) != rows:
                    raise ValueError("Matched drawings differ across searches")
        screen = summarize(base)
        summary = summarize(combined)
        pick = summary["winner"]
        reports[key] = dict(
            screen=screen,
            refined=summary,
            shortlist=chosen,
            first=names[0],
            screen_position=chosen.index(pick) + 1,
            first_prediction=s.summaries(combined.get(names[0], base[names[0]])),
            original_order=names.index(pick) + 1,
            full_rank=plan["arms"][key]["rows"][names.index(pick)][2],
            initially_selected=list(plan["arms"][key]["rows"][0]),
        )
        proposals[key] = pick
    proposals[FINAL[-1]] = reports["neighbors"]["first"]
    total = s.N * len(ARMS) * (COUNT + 2 * KEEP)
    return dict(
        arms=reports,
        proposals=proposals,
        unique=sorted(set(proposals.values())),
        launches=total,
        repeats=total,
    )
