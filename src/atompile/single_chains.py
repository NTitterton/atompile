"""Give one physical endpoint one score, independent of the rest of its list."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import exchange_prompt as prompt
from . import exchange_strategy as previous

a = prompt.api
RULES = "856993903bfeb2548fb908ace72d6f878bc1a83da8b82004fdd796e0985395c7"
BRANCHES = ("isolated", "guided")
SHAPE = dict(train=(996, 83386, 36803, 541980), test=(440, 38349, 4109, 114207))
WIDTH = a.MAX_CHAINS


def prior(marker):
    """Fixed logit in units of the 0.2% improvement target, using only the visible bin."""
    if type(marker) is not str or not re.fullmatch(r" [+-][0-8][0-9]{11}\?", marker):
        raise ValueError("Invalid chain marker")
    level = int(marker[-4:-1])
    strength = math.asinh((2 ** (level / 32.0) - 1) / 2000)
    return strength if marker[1] == "+" else -strength


@dataclass(frozen=True)
class Catalog:
    labels: tuple[str, ...]
    index: np.ndarray

    def stats(self, rows):
        return (
            len(rows),
            int(np.sum(self.index >= 0)),
            len(self.labels),
            sum(len(r["pairs"]) for r in rows),
        )

    def fixed(self):
        return np.array([prior(m) for m in self.labels], dtype=np.float64)

    def project(self, scores):
        """Map a label vector to compact queries. A padded slot is never a candidate."""
        x = np.asarray(scores)
        if x.shape != (len(self.labels),) or x.dtype.kind != "f" or not np.all(np.isfinite(x)):
            raise ValueError("Expected one finite score per label")
        return np.where(self.index >= 0, x[self.index], 0).astype(np.float64)

    def adversary(self, residual):
        """Keep multiplicities and average in lexicographic label order."""
        r = np.asarray(residual)
        if r.shape != (len(self.labels), 8) or r.dtype.kind != "f" or not np.isfinite(r).all():
            raise ValueError("Expected eight finite logits per label")
        return np.stack([r[np.sort(v[v >= 0])].mean(axis=0, dtype=np.float64) for v in self.index])


def catalog(rows, *, order="original"):
    if (
        not rows
        or len(rows) > 996
        or order not in ("original", "reverse", "interleave")
        or len(set(r["id"] for r in rows)) != len(rows)
    ):
        raise ValueError("Expected distinct gears in a known order")
    listed = []
    labels = set()
    for row in rows:
        chain = prompt.markers(row, "original")[:-1]
        if order == "reverse":
            chain.reverse()
        if order == "interleave":
            chain = chain[1::2] + chain[::2]
        listed.append(chain)
        labels.update(chain)
    names = tuple(sorted(labels))
    lookup = {tag: j for j, tag in enumerate(names)}
    index = np.full((len(rows), WIDTH), -1, dtype=np.int64)
    for i, seq in enumerate(listed):
        index[i, : len(seq)] = [lookup[v] for v in seq]
    index.flags.writeable = False
    return Catalog(names, index)


def back(rows, scores, order):
    """Restore physical order without using the values of any chain scores."""
    if scores.shape != (len(rows), WIDTH) or order not in ("original", "reverse", "interleave"):
        raise ValueError("Unknown layout")
    out = np.zeros_like(scores)
    for i, row in enumerate(rows):
        index = list(range(len(row["chains"])))
        if order == "reverse":
            index.reverse()
        if order == "interleave":
            index = index[1::2] + index[::2]
        out[i, index] = scores[i, : len(index)]
    return out


def check_orders(rows, values):
    """Compare all endpoint logits after reindexing, including unresolved physical ties."""
    seen = {}
    for name in ("original", "reverse", "interleave"):
        panel = catalog(rows, order=name)
        for role, vector in values.items():
            out = back(rows, panel.project(vector), name)
            if not np.array_equal(seen.setdefault(role, out), out):
                raise ValueError("A chain score changed with list order")
    return {key: previous.choices(rows, z) for key, z in seen.items()}


def centered(adapted, base):
    """Form both logit contrasts, then subtract with the same float32 rounding as the model."""
    if (
        base.ndim != 2
        or base.shape[1] != 2
        or base.shape != adapted.shape
        or base.dtype != np.float32
        or adapted.dtype != np.float32
    ):
        raise ValueError("Expected two model logits per endpoint")
    z = (adapted[:, 0] - adapted[:, 1]) - (base[:, 0] - base[:, 1])
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite residual")
    return z.astype(np.float64)


def policy(panel, branch, adapted, base):
    if branch not in BRANCHES or len(base) != len(panel.labels):
        raise ValueError("Unknown initial policy")
    delta = centered(adapted, base)
    return delta + panel.fixed() if branch == "guided" else delta
