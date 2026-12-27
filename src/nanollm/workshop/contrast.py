"""How often did sibling replies supply a useful comparison during training?"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import fmean

from nanollm.rival import game, program

from . import study

PARENTS = ["id", "round", "lane", "parent", "choice", "selected", "grade"]
CHILDREN = ["id", "candidate", "build", "grade", "code", "reward", "advantage", "retained"]


def decision(parent, replies):
    """Compare the four replies with one another and separately with their parent."""
    ordered = sorted(replies, key=lambda r: r["candidate"])
    if [r["candidate"] for r in ordered] != [1, 2, 3, 4] or any(
        parent["id"] != r["id"] for r in ordered
    ):
        raise ValueError("Expect four siblings per parent")
    i = parent["choice"]
    if i not in range(5) or any(r["retained"] != (r["candidate"] == i) for r in ordered):
        raise ValueError("Wrong promotion")
    start = game.Build(**parent["parent"])
    builds = [game.Build(**r["build"]) for r in ordered]
    if [start, *builds][i] != game.Build(**parent["selected"]):
        raise ValueError("Wrong next build")
    codes = [program.Edit.parse(r["code"]) for r in ordered]
    if [m.apply(start) for m in codes] != builds:
        raise ValueError("Commands do not yield the recorded machines")

    grades = [parent["grade"], *(r["grade"] for r in ordered)]
    if any(not 0.0 <= g <= 1.0 for g in grades):
        raise ValueError("Invalid unshaped score")
    observed = {}
    for build, g in zip([start, *builds], grades, strict=True):
        if observed.setdefault(build, g) != g:
            raise ValueError("Identical builds in one group disagree")
    adv = [r["advantage"] for r in ordered]
    rewards = [r["reward"] for r in ordered]
    if not all(math.isfinite(x) for x in [*rewards, *adv]) or any(
        not math.isclose(a, value - fmean(rewards[:j] + rewards[j + 1 :]), abs_tol=1e-12)
        for j, (a, value) in enumerate(zip(adv, rewards, strict=True))
    ):
        raise ValueError("Expected four centered advantages")

    return dict(
        unique=len(set(builds)),
        distinct_cuts=len({(b.driver, b.follower) for b in builds}) > 1,
        pair_059=sum(b.driver == 0 and b.follower == 59 for b in builds),
        moves=sum(b != start for b in builds),
        nonzero=any(a != 0 for a in adv),
        mass=math.fsum(abs(a) for a in adv),
        spread=max(grades[1:]) - min(grades[1:]),
        promoted=i != 0,
        gain=grades[i] - grades[0],
        available=max(grades) - grades[0],
        top=max(grades) == grades[i],
    )


def summarize(rows):
    counts = Counter(r["unique"] for r in rows)
    return dict(
        parents=len(rows),
        distinct_builds={str(i): counts[i] for i in range(1, 5)},
        multiple_cuts=sum(r["distinct_cuts"] for r in rows),
        intact_059=sum(r["pair_059"] for r in rows),
        changed=sum(r["moves"] for r in rows),
        nonzero_advantage=sum(r["nonzero"] for r in rows),
        absolute_advantage=math.fsum(r["mass"] for r in rows),
        different_scores=sum(r["spread"] > 0 for r in rows),
        spread_at_least_001=sum(r["spread"] >= 0.01 for r in rows),
        promotions=sum(r["promoted"] for r in rows),
        improvements=sum(r["gain"] > 0 for r in rows),
        losses=sum(r["gain"] < 0 for r in rows),
        below_best=sum(not r["top"] for r in rows),
        mean_gain=fmean(r["gain"] for r in rows),
        best_possible_gain_in_group=fmean(r["available"] for r in rows),
    )


def analyze(parents, replies):
    config = study.settings()["league"]
    n, k = config["rounds"], config["lanes"]
    frames = {}
    for row in parents:
        key = row["round"], row["lane"]
        if key in frames or row["id"] != f"league.{key[0]:03}.{key[1]:02}":
            raise ValueError("Repeated parent or wrong ID")
        frames[key] = row
    if set(frames) != {(s, j) for s in range(n) for j in range(k)}:
        raise ValueError("Missing or unexpected parent")
    siblings = defaultdict(list)
    for r in replies:
        siblings[r["id"]].append(r)
    data = [decision(p, siblings.pop(p["id"], [])) for _, p in sorted(frames.items())]
    if siblings:
        raise ValueError("Orphaned reply")
    return dict(
        protocol=study.PIN,
        total=summarize(data),
        by_eight_rounds=[summarize(data[j : j + 8 * k]) for j in range(0, n * k, 8 * k)],
    )
