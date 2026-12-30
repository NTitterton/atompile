"""A single equal-mass change after observing a 128-start launch panel."""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from . import motion_search as screen

TRAIN = 512
NEW = 128
DEMO = 16
TOTAL = TRAIN + NEW + DEMO
ACTIONS = 48
SEED = 71003427
STEP = 20
G = 49
PARTS = ("train", "test", "example")
PHASES = ("measure", "repeat")
CONDITIONS = (
    "speed moving +",
    "speed moving -",
    "speed rest +",
    "speed rest -",
    "torque moving +",
    "torque moving -",
    "torque rest +",
    "torque rest -",
)


def stamp(data):
    return hashlib.sha256(
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def edits(word):
    """Original first, followed by 48 different one-tooth edits in decision order."""
    screen.number(word)
    return [word] + [
        word[:i] + d + word[i + 1 :] for i, a in enumerate(word) for d in "0123" if d != a
    ]


def action(word, i):
    if type(i) is not int or not 0 <= i < ACTIONS:
        raise ValueError("Need a legal tooth change")
    pos = i // 3
    return pos, int(edits(word)[1 + i][pos])


def near(used, candidate):
    """Reject any cyclic predecessor within two base-four substitutions."""
    # One low bit per tooth if either member of the pair changed.
    diff = used ^ np.uint32(candidate)
    bits = (diff | (diff >> 1)) & np.uint32(0x55555555)
    # Two rounds of clearing the least set bit, with unsigned wraparound.
    bits &= bits - np.uint32(1)
    bits &= bits - np.uint32(1)
    return bool(np.any(bits == 0))


def spins(word):
    screen.number(word)
    return [int(word[j:] + word[:j], 4) for j in range(16)]


def draw(earlier, blocked, examples):
    if (
        len(set(earlier)) != 6656
        or len(examples) != DEMO
        or len(set(examples)) != DEMO
        or sorted(examples) != list(examples)
        or not set(examples) <= set(earlier)
        or examples[0] != "0" * 16
        or len(blocked) != 17619
    ):
        raise ValueError("Changed population or exclusions")

    def valid(w):
        return all(screen.number(v) not in blocked for v in edits(w))

    if any(not valid(w) for w in examples):
        raise ValueError("An example cannot accept every change")
    prior = np.array([v for w in earlier for v in spins(w)], dtype=np.uint32)
    n = TRAIN + NEW
    storage = np.empty(len(prior) + 16 * n, dtype=np.uint32)
    storage[: len(prior)] = prior
    offset = len(prior)
    accepted = []
    rng = random.Random(SEED)
    repeats = unbalanced = 0
    while len(accepted) < n:
        if repeats + unbalanced > 20000:
            raise ValueError("Unexpected proposal rejection rate")
        key = rng.getrandbits(32)
        w = screen.name(key)
        if not valid(w):
            unbalanced += 1
        elif near(storage[:offset], key):
            repeats += 1
        else:
            storage[offset : offset + 16] = spins(w)
            offset += 16
            accepted.append(w)
    return dict(
        train=accepted[:TRAIN],
        test=accepted[TRAIN:],
        example=list(examples),
        rejected=dict(balance=unbalanced, distance=repeats),
    )


def panel_ids(part):
    if part == "train":
        return range(TRAIN)
    if part == "test":
        return range(TRAIN, TRAIN + NEW)
    if part == "example":
        return range(TRAIN + NEW, TOTAL)
    raise ValueError("Unknown launch split")


def draft(plan, i):
    if type(i) is not int or not 0 <= i < TOTAL:
        raise ValueError("Invalid launch question")
    for part in PARTS:
        rows = panel_ids(part)
        if i in rows:
            return plan[part][i - rows.start]
    raise ValueError("Missing launch question")


def trials(split, i):
    if type(i) is not int or not 0 <= i < TOTAL:
        raise ValueError("Invalid question")
    if split == "inputs":
        return range(G if i < TRAIN else 1)
    if split == "answers" and i >= TRAIN:
        return range(1, G)
    raise ValueError("Unknown or crossed launch panel")


def prompt(word, result):
    screen.number(word)
    if not isinstance(result, screen.Outcome):
        raise ValueError("Need a measured starting report")
    masks = screen.flags(result.passed).reshape(16, 8).T
    readings = [
        f"{i} {n}: " + "".join(map(str, bits.astype(int)))
        for i, (n, bits) in enumerate(zip(CONDITIONS, masks, strict=True))
    ]
    return "\n".join(
        [
            "Repair one H16 follower tooth driven by S8. Brake 925 pN nm. Keep the change only for more passing starts.",
            "Equal mass omitted rows: 0 lower+, 1 lower-, 2 upper+, 3 upper-.",
            "Current cuts by tooth 0 to 15: " + " ".join(word),
            "Starts by condition and opening 0 to 15 (1 passes, 0 fails):",
            *readings,
            "Increase total passes. A tester challenges one condition. Score a replacement digit at each tooth and a condition at T.",
        ]
    )


def points(outcome):
    if not isinstance(outcome, screen.Outcome):
        raise ValueError("Expected pass mask")
    return [(outcome.passed & t).bit_count() for t in screen.TYPES]


def changes(results):
    if len(results) != G:
        raise ValueError("Need the parent and every one-tooth repair")
    counts = np.array([points(x) for x in results], dtype=np.int64)
    return counts[1:] - counts[0]


def payoffs(delta):
    """Twice the payoff before scaling. Integer values avoid tie ambiguity."""
    if (
        delta.ndim != 3
        or delta.shape[1:] != (ACTIONS, 8)
        or delta.dtype != np.int64
        or len(delta) == 0
        or np.max(delta) > 16
        or np.min(delta) < -16
    ):
        raise ValueError("Expected exact changes in start counts")
    g = np.maximum(0, delta.sum(axis=2, keepdims=True))
    return 2 * g + np.clip(delta, -g, g)


def teacher(results):
    changes_by_type = changes(results)

    def score(i):
        row = changes_by_type[i]
        return int(row.sum()), int(row.min()), results[1 + i].reserve.bit_count(), -i

    return max(range(ACTIONS), key=score)


def prior(words, delta):
    """Mean positive increase for each physical intervention seen in training."""
    if len(words) != len(delta) or len(set(words)) != len(words) or len(words) != TRAIN:
        raise ValueError("Expected every distinct training draft")
    payoffs(delta)
    mass = np.zeros((16, 4, 4), dtype=np.int64)
    counts = np.zeros_like(mass)
    for name, row in zip(words, np.maximum(0, delta.sum(axis=2)), strict=True):
        for j, w in enumerate(edits(name)[1:]):
            k = j // 3
            idx = k, int(name[k]), int(w[k])
            mass[idx] += row[j]
            counts[idx] += 1
    off = np.ones_like(mass, dtype=bool)
    off[:, np.arange(4), np.arange(4)] = False
    if np.any(~counts[off].astype(bool)):
        raise ValueError("Missing change type in training")
    return dict(total=mass.tolist(), count=counts.tolist())


def suggest(table, word):
    scores = []
    for i, w in enumerate(edits(word)[1:]):
        k = i // 3
        a, b = int(word[k]), int(w[k])
        count = table["count"][k][a][b]
        value = table["total"][k][a][b]
        if (
            type(count) is not int
            or not 1 <= count <= TRAIN
            or type(value) is not int
            or not 0 <= value <= count * 128
        ):
            raise ValueError("Invalid training estimate")
        scores.append(value / count)
    return max(range(ACTIONS), key=scores.__getitem__)
