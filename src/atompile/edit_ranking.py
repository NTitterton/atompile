"""A shared score for one Sectors edit, independent of its place in a list."""

from __future__ import annotations

from itertools import permutations

import numpy as np

from . import sectors as game

VIEWS = ("plain", "ranked")
PERMUTATIONS = np.asarray(list(permutations(range(6))), dtype=np.int64)
PERMUTATIONS.setflags(write=False)


def ordering(obs):
    game.validate(obs)
    rows = obs["options"]
    if len(set(map(tuple, rows))) != 6:
        raise ValueError("Identical displayed edits")
    return sorted(range(6), key=rows.__getitem__)


def counts(obs):
    """Ranks without breaking a tie between equal displayed values."""
    game.validate(obs)
    x = np.array(obs["options"])[:, 8:10]
    return (x[:, None, :] < x[None, :, :]).sum(1)


def prompt(obs, option, view):
    if view not in VIEWS:
        raise ValueError("Different edit view")
    game.integer(option, 0, 5)
    game.validate(obs)
    row = obs["options"][option]
    lines = [
        "Choose a carbon gear edit to raise stiffness by 2000 ppm around the rim. Tester seeks failure in sectors 0-7, 45 degrees each from +x counterclockwise.",
        f"Pair {obs['mass_Da']} Da. Spring score x1000 {obs['score_milli']}.",
        "Count, cut and fill centers (degrees, radius and z in 0.1 A), estimated loss, gain, net in ppm:",
        " ".join(map(str, row)),
    ]
    if view == "ranked":
        a, b = counts(obs)[option]
        lines.append(f"Others with greater gain {a}, greater net {b}.")
    return "\n".join([*lines, "Designer A favor B skip. Tester 0-7."])


def questions(obs, view):
    return [prompt(obs, j, view) for j in ordering(obs)]


def physical(obs, values):
    """Restore canonical scalar scores to physical menu order."""
    data = np.asarray(values)
    if data.shape != (6,) or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError("Expected six finite edit scores")
    order = ordering(obs)
    scores = np.empty_like(data)
    scores[order] = data
    return scores, order[int(data.argmax())]


def invariance(obs):
    """Check the mapping for all 720 input orders with all six possible winners.

    Permutations index the original options in display order. For each order
    find the six slots holding the sorted feature tuples. Gathering those
    slots must restore every original tuple. This tests all possible policy
    choices (including tied scores with a stable sorted tie break).
    """
    ids = np.asarray(ordering(obs))
    ranks = np.argsort(ids)
    inverse = np.argsort(ranks[PERMUTATIONS], axis=1)
    original = np.take_along_axis(PERMUTATIONS, inverse, axis=1)
    if not np.array_equal(original, np.broadcast_to(ids, original.shape)):
        raise ValueError("Different physical actions under a permutation")
    return int(len(original))


def features(obs):
    a = counts(obs).astype(float)
    return np.column_stack([game.features(obs), a, a**2, a == 0, a == 1])


class Ordinal:
    """A second ridge control with access to the same two ordinal summaries."""

    def __init__(self, observations, bits):
        if len(observations) != len(bits) or not len(bits):
            raise ValueError("Missing training labels")
        x = np.stack([features(o) for o in observations])
        y = np.stack([game.score(b) for b in bits])
        x = (x - x.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
        y = (y - y.mean(1, keepdims=True)).ravel()
        scale = x.std(0)
        scale[scale < 1e-9] = 1.0
        u = x / scale
        self.weights = np.linalg.solve(u.T @ u + np.eye(u.shape[1]), u.T @ y) / scale
        if not np.isfinite(self.weights).all():
            raise ValueError("Invalid regression")

    def predict(self, data):
        x = features(data)
        return int(np.round((x - x.mean(0)) @ self.weights, 10).argmax())
