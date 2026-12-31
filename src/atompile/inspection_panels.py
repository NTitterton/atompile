"""Exclude all rotations of the old publications and each new repair neighborhood."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import one_inspection as p
from .fetch import digest

game, screen, prior = p.game, p.screen, p.old
PLAN, PICKS, PIN = p.PLAN, p.PICKS, p.PIN
DRAWS = p.EVAL
OUT = dict(initial=p.INIT, alternatives=p.ALTS)
BLOCKS, LIMIT = prior.BLOCKS, prior.LIMIT
jobs, rows, index = prior.jobs, prior.rows, prior.index


def classes(words):
    return {min(game.spins(q)) for parent in words for q in game.edits(parent)}


def independent(drafts, omitted, protected, series):
    """Enumerate the complete neighborhoods after drawing, independently of radius tests."""
    past = classes(protected)
    if len(past) != prior.DRAWS * game.G:
        raise ValueError("Different historical rotation classes")
    if len(drafts) != DRAWS or len(set(drafts)) != DRAWS:
        raise ValueError("Wrong number of independent drafts")
    unique = prior.validate(drafts, omitted, series)
    current = classes(drafts)
    if unique != len(current) or unique != DRAWS * game.G or past & current:
        raise ValueError("A cyclic neighbor is repeated or was used for training")
    return game.stamp(sorted(current)), game.stamp(sorted(past))


def draw(before, omitted, retired):
    if (
        game.stamp(retired) != p.h.PLAN
        or game.stamp(before) != digest(p.h.p.previous.PLAN)
        or len(omitted.classes) != prior.PREVIOUS
        or len(omitted.unbalanced) != prior.REMOVED
    ):
        raise ValueError("Changed prior studies")
    series = np.asarray([v for w in before["drafts"] for v in game.spins(w)], dtype=np.uint32)
    parents = retired["drafts"]
    used = np.empty(16 * (len(parents) + DRAWS), dtype=np.uint32)
    used[: 16 * len(parents)] = [v for w in parents for v in game.spins(w)]
    rejected = Counter(history=0, overlap=0, series=0)
    rng = random.Random(p.SEED)
    drafts = []
    for _ in range(150000):
        k = rng.getrandbits(32)
        w = screen.name(k)
        count = (len(parents) + len(drafts)) * 16
        if prior.conflict(series, k):
            rejected["series"] += 1
        elif game.near(used[:count], k):
            rejected["overlap"] += 1
        elif not all(omitted.valid(q) for q in game.edits(w)):
            rejected["history"] += 1
        else:
            used[count : count + 16] = game.spins(w)
            drafts.append(w)
            if len(drafts) == DRAWS:
                break
    new, old = independent(drafts, omitted, parents, series)
    return dict(
        version="inspection-panel-1",
        protocol=PIN,
        seed=p.SEED,
        prior=game.stamp(before),
        preserve=p.h.PLAN,
        omitted=game.stamp(sorted(omitted.classes)),
        unbalanced=game.stamp(sorted(omitted.unbalanced)),
        excluded_orbits=old,
        rotations=new,
        process=digest(Path(__file__)),
        rejected=dict(rejected),
        size=DRAWS * game.G,
        drafts=drafts,
    )
