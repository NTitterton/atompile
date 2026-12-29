"""After grading, bound sensitivity to repeated single-edit questions.

Treat each recorded score as a possible common answer to that exact text.
This asks what happens if we remove the observed inconsistency, not what
the model would answer with a new batch size or a different implementation.
"""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.workshop import ranking_loads as v

c = v.c
OUTPUT = Path("reports/ranking-aliases.json")


def sensitivity(order, scores, groups, utility, decisions):
    n = len(order)
    ix = np.arange(n)
    if (
        n < 1
        or order.shape != (n, 6)
        or scores.shape != (n, 6)
        or utility.shape != (n, 6)
        or order.dtype.kind not in "iu"
        or (np.sort(order, axis=1) != np.arange(6)).any()
        or not np.isfinite(scores).all()
        or not np.isfinite(utility).all()
    ):
        raise ValueError("Invalid menu or score")
    original = order[ix, scores.argmax(1)]
    if original.tolist() != decisions:
        raise ValueError("Recorded decision did not match raw scores")
    before = utility[ix, original]
    slots = []
    seen = set()
    if math.prod(map(len, groups)) > 100_000:
        raise ValueError("Too many assignments for enumeration")
    inverse = np.argsort(order, axis=1)
    for group in groups:
        if len(group) < 2:
            raise ValueError("Group without repeats")
        locations = []
        for i, j in group:
            if (i, j) in seen or not 0 <= i < n or not 0 <= j < 6:
                raise ValueError("Repeated or invalid occurrence")
            seen.add((i, j))
            locations.append((i, inverse[i, j]))
        slots.append(locations)
    changes, flips, passes = [], [], []
    possible = set()
    for source in itertools.product(*slots):
        copied = scores.copy()
        for targets, origin in zip(slots, source, strict=True):
            for dest in targets:
                copied[dest] = scores[origin]
        winners = order[ix, copied.argmax(1)]
        after = utility[ix, winners]
        flips.append(int(np.count_nonzero(original != winners)))
        possible.update(np.flatnonzero(original != winners).tolist())
        changes.append(float((after - before).mean()))
        passes.append(int((after == 1).sum()))
    return dict(
        assignments=len(changes),
        affected=sorted(possible),
        original=float(before.mean()),
        flips=[min(flips), max(flips)],
        change=[min(changes), max(changes)],
        passes=[min(passes), max(passes)],
    )


def audit(report):
    if digest(v.k.REPORT) != report:
        raise ValueError("Check the original grades")
    grades = v.k.read(v.k.REPORT)
    seal = grades["choices"]
    rows, _, doc, data = v.sealed(seal)
    if digest(v.k.MEASURES) != grades["test"]:
        raise ValueError("Changed load readings")
    matrices = v.load(seal, rows)
    utility = np.stack([c.game.score(c.game.outcomes(y)) for y in matrices])
    obs = [c.game.observe(x) for x in rows]
    order = np.array([c.rank.ordering(x) for x in obs])
    table = grades["panels"]["main.2000"]["results"]
    views = {}
    for view in c.rank.VIEWS:
        groups = c.duplicates(obs, view)
        z = c.project(view, obs, data[view])
        players = {}
        for key in c.DESIGNERS:
            method = "base" if key == "base" else key.split("-")[1]
            seed = 0 if key == "base" else c.prior.SEEDS.index(int(key.split("-")[0]))
            players[key] = record = sensitivity(
                order, z[key][:, :6], groups, utility, doc["views"][view]["choices"][key]
            )
            if not math.isclose(
                record["original"],
                table[view + "." + method]["scores"][seed],
                abs_tol=1e-14,
                rel_tol=0,
            ):
                raise ValueError("Different original score")
        views[view] = dict(groups=groups, players=players)
    return dict(
        version="repeated-questions-1", grades=report, script=digest(Path(__file__)), views=views
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true")
    g.add_argument("--verify", action="store_true")
    a = p.parse_args()
    result = audit(a.report)
    if a.record:
        import json

        with OUTPUT.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    elif v.k.c.encode(result) != v.k.c.encode(v.k.read(OUTPUT)):
        raise ValueError("Different sensitivity to repeated questions")
    print("diagnostic", digest(OUTPUT))


if __name__ == "__main__":
    main()
