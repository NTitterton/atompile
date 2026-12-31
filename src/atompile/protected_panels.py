"""Design a 2,048-draft study, keeping all rotations of each neighborhood together."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import protected_starts as p
from .fetch import digest

game, screen = p.g, p.s
PLAN, PICKS, PIN = p.PLAN, p.PICKS, p.PIN
OUT = dict(initial=p.INIT, alternatives=p.ALTS)
SIZE = p.GROUP
DRAWS = p.N
BLOCKS = range(DRAWS // SIZE)
LIMIT = 26_000_000
PREVIOUS = 69239
REMOVED = 17619


def conflict(rotations, key):
    """A parent at distance five cannot meet a path of three other repairs in one move."""
    if (
        rotations.ndim != 1
        or rotations.dtype != np.uint32
        or len(rotations) % 16
        or type(key) is not int
        or not 0 <= key < 2**32
    ):
        raise ValueError("Expected complete sets of rotations and a single key")
    diff = rotations ^ np.uint32(key)
    bits = (diff | (diff >> 1)) & np.uint32(0x55555555)
    for _ in range(4):
        bits &= bits - np.uint32(1)
    return bool(np.any(bits == 0))


def validate(drafts, omitted, rotations):
    """Check direct orbit ownership independently of the parent-parent radius test."""
    owner = {}
    for i, w in enumerate(drafts):
        if conflict(rotations, screen.number(w)):
            raise ValueError("An earlier three-turn trajectory could reach this group")
        for q in game.edits(w):
            key = min(game.spins(q))
            if owner.setdefault(key, i) != i or not omitted.valid(q):
                raise ValueError("Overlapping neighborhoods or ineligible replacement")
    return len(owner)


def draw(before, omitted):
    if (
        len(omitted.classes) != PREVIOUS
        or len(omitted.unbalanced) != REMOVED
        or game.stamp(before) != digest(p.previous.PLAN)
        or len(before["drafts"]) != p.previous.N
    ):
        raise ValueError("Unexpected history of cut patterns")
    earlier = np.array([k for w in before["drafts"] for k in game.spins(w)], dtype=np.uint32)
    used = np.empty(16 * DRAWS, dtype=np.uint32)
    rng = random.Random(p.SEED)
    drafts = []
    denied = Counter(history=0, overlap=0, series=0)
    while len(drafts) < DRAWS:
        if sum(denied.values()) > 100000:
            raise ValueError("Unexpected number of rejected drawings")
        k = rng.getrandbits(32)
        w = screen.name(k)
        n = len(drafts) * 16
        if conflict(earlier, k):
            denied["series"] += 1
        elif game.near(used[:n], k):
            denied["overlap"] += 1
        elif not all(omitted.valid(v) for v in game.edits(w)):
            denied["history"] += 1
        else:
            used[n : n + 16] = game.spins(w)
            drafts.append(w)
    orbits = validate(drafts, omitted, earlier)
    return dict(
        version="protected-plan-1",
        rules=PIN,
        seed=p.SEED,
        study=game.stamp(before),
        prior=game.stamp(sorted(omitted.classes)),
        removed=game.stamp(sorted(omitted.unbalanced)),
        previous=PREVIOUS,
        unbalanced=REMOVED,
        rotations=orbits,
        process=digest(Path(__file__)),
        rejected=dict(denied),
        drawings=DRAWS * game.G,
        drafts=drafts,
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
