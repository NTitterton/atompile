"""A prospective panel of new follower drawings. Keep alternatives sealed until submission."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import numpy as np

from . import tooth_neighbors as model
from .fetch import digest

game = model.launch
screen = game.screen
PIN = "882c6f32d56a55fac619014d5048fd0eed85453f2790a080650dbbca50ab9812"
RULE = Path("configs/neighbor-repairs.json")
OLD = Path("reports/launch-repair-plan.json")
TRAINING = Path("reports/launch-training.json")
DEV = Path("reports/tooth-neighbors.json")
PLAN = Path("reports/neighbor-drawings.json")
OUT = {k: Path(f"reports/neighbor-{k}.json") for k in ("initial", "alternatives")}
PICKS = Path("reports/neighbor-choices.json")
LIMIT = 7_000_000
DRAWS = 512
SIZE = 8
BLOCKS = range(DRAWS // SIZE)
SEED = 260102731
OFFSETS = dict(singles=(), adjacent=((1,),), distant=model.CONTROL, neighbors=model.LOCAL)


def settings():
    if digest(RULE) != PIN:
        raise ValueError("Changed Neighbor Repairs protocol")
    cfg = json.loads(RULE.read_bytes())
    if (
        cfg["version"] != "neighbor-repairs-1"
        or cfg["draw_seed"] != SEED
        or cfg["fresh"] != DRAWS
        or cfg["group"] != SIZE
        or cfg["old_train"] != game.TRAIN
        or cfg["old_test"] != game.NEW
        or cfg["coefficient_scale"] != model.SCALE
        or cfg["folds"] != model.FOLDS
        or cfg["ridge"] != model.PENALTY
        or cfg["grid"] != [2, 2, game.STEP]
        or cfg["actions"] != game.ACTIONS
        or cfg["starts"] != screen.N
        or game.stamp(cfg["distances"]) != game.stamp(OFFSETS)
    ):
        raise ValueError("Different training or validation settings")
    for name, expected in cfg["sources"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Changed comparison source {name}")
    return cfg


def training():
    """Read the original 512 *whole* neighborhoods. Ignore all later blocks."""
    cfg = settings()
    words = json.loads(OLD.read_bytes())["train"]
    study = json.loads(TRAINING.read_bytes())
    if (
        len(set(words)) != game.TRAIN
        or len(words) != game.TRAIN
        or study["archive"] != cfg["sources"][str(TRAINING) + ".gz"]
    ):
        raise ValueError("Unexpected training data")
    with gzip.open(str(TRAINING) + ".gz", "rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized training archive")
    groups = json.loads(raw)
    changes = []
    for i in range(game.TRAIN // SIZE):
        batch = groups[i]
        if len(batch) != SIZE * game.G:
            raise ValueError("Missing training rows")
        for j in range(SIZE):
            word = words[i * SIZE + j]
            block = batch[j * game.G : (j + 1) * game.G]
            if [k for k, _ in block] != game.edits(word):
                raise ValueError("Different draft or action order")
            changes.append(game.changes([screen.Outcome.unpack(row) for _, row in block]))
    delta = np.stack(changes)
    if game.prior(words, delta) != study["table"]:
        raise ValueError("Different original table")
    return words, delta, study["table"]


def development(words, change):
    """Exploratory eight-fold scores and the coefficients for future use."""

    def summary(actions):
        gains = change[np.arange(len(words)), actions]
        return dict(
            actions=actions.tolist(),
            signed=int(gains.sum()),
            positive=int(np.maximum(gains, 0).sum()),
            improved=int(np.sum(gains > 0)),
            unchanged=int(np.sum(gains == 0)),
            worse=int(np.sum(gains < 0)),
            by_fold=[int(np.maximum(gains[j :: model.FOLDS], 0).sum()) for j in range(model.FOLDS)],
        )

    entries = {"table": summary(model.table(words, change))}
    full = {}
    for name, offset in OFFSETS.items():
        for cost in (10, 150, model.PENALTY) if name == "neighbors" else (model.PENALTY,):
            prior, scores = model.solve(words, change, offset, cost)
            key = name if cost == model.PENALTY else f"{name}_{cost}"
            if key == name:
                full[key] = prior.weights
            entries[key] = dict(
                **summary(scores.argmax(1)),
                penalty=cost,
                terms=len(prior.weights),
                scores=game.stamp(scores.tolist()),
            )
    return dict(
        version="tooth-neighbors-1",
        rules=PIN,
        source=digest(Path(model.__file__)),
        groups=len(words),
        actions=int(change.size),
        drafts=game.stamp(words),
        delta=game.stamp(change.tolist()),
        folds=model.FOLDS,
        choices=entries,
        maximum=int(np.maximum(change.max(1), 0).sum()),
        uniform_sum=int(np.maximum(change, 0).sum()),
        coefficient_scale=model.SCALE,
        weights=full,
    )


def replay():
    """Group checks, signed labels and out-of-fold repair scores for LoRA training."""
    words, delta, table = training()
    change = delta.sum(2)
    report = json.loads(DEV.read_bytes())
    if game.stamp(report) != game.stamp(development(words, change)):
        raise ValueError("Different reference fit")
    prior, scores = model.solve(words, change)
    if (
        prior.weights != tuple(report["weights"]["neighbors"])
        or game.stamp(scores.tolist()) != report["choices"]["neighbors"]["scores"]
    ):
        raise ValueError("Changed local estimates")
    return words, delta, table, prior, scores


def draw(earlier, old, blocked):
    """Sample equally weighted words and reject close cyclic relatives."""
    history = list(earlier) + old["train"] + old["test"]
    if (
        len(earlier) != 6656
        or len(set(history)) != 6656 + game.TRAIN + game.NEW
        or len(history) != len(set(history))
        or len(blocked) != 17619
        or not set(old["example"]) <= set(earlier)
    ):
        raise ValueError("Different exclusion set")
    used = np.empty(16 * (len(history) + DRAWS), dtype=np.uint32)
    offset = 16 * len(history)
    used[:offset] = [k for word in history for k in game.spins(word)]
    accepted = []
    rng = random.Random(SEED)
    balance = distance = 0
    while len(accepted) < DRAWS:
        if balance + distance > 20000:
            raise ValueError("Unexpected proposal rejection rate")
        k = rng.getrandbits(32)
        word = screen.name(k)
        if any(screen.number(w) in blocked for w in game.edits(word)):
            balance += 1
        elif game.near(used[:offset], k):
            distance += 1
        else:
            used[offset : offset + 16] = game.spins(word)
            offset += 16
            accepted.append(word)
    return dict(
        version="neighbor-drawings-1",
        rules=PIN,
        seed=SEED,
        previous=game.stamp(history),
        population=len(history),
        drafts=accepted,
        rejected=dict(balance=balance, distance=distance),
    )


def index(block):
    if type(block) is not int or block not in BLOCKS:
        raise ValueError("Outside the fresh panel")
    return range(block * SIZE, (block + 1) * SIZE)


def jobs(panel, split, block):
    if split not in OUT:
        raise ValueError("Unknown panel phase")
    words = [panel["drafts"][i] for i in index(block)]
    if split == "initial":
        return words
    return [name for w in words for name in game.edits(w)[1:]]


def rows(panel, split, groups):
    """Require exactly one outcome for every requested word in immutable order."""
    if len(groups) != len(BLOCKS) or split not in OUT:
        raise ValueError("Unexpected panel")
    width = 1 if split == "initial" else game.ACTIONS
    results = []
    seen = set()
    for i, block in enumerate(groups):
        expected = jobs(panel, split, i)
        data = []
        for name, row in zip(expected, block, strict=True):
            if not isinstance(row, list) or len(row) != 2 or row[0] != name or name in seen:
                raise ValueError("Missing, substituted or repeated drawing")
            seen.add(name)
            data.append(screen.Outcome.unpack(row[1]))
        results.extend(data[j * width : (j + 1) * width] for j in range(SIZE))
    if len(results) != DRAWS or len(seen) != DRAWS * width:
        raise ValueError("Different validation budget")
    return results


def prompts(panel, initial, swap=False):
    """Only starting reports can be shifted. Keep every original cut in its own prompt."""
    if len(initial) != DRAWS or any(len(a) != 1 for a in initial) or type(swap) is not bool:
        raise ValueError("Expected only the starting reports")
    if len(panel["drafts"]) != DRAWS:
        raise ValueError("Wrong panel size")
    return [
        game.prompt(word, initial[(i + int(swap)) % DRAWS][0])
        for i, word in enumerate(panel["drafts"])
    ]
