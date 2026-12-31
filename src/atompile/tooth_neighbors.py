"""Learn local tooth interactions from whole groups of measured single changes.

The features describe one drawing. A training row is a difference of two
feature vectors at the same mass. One scalar potential therefore assigns
opposite changes to the two directions of the same edit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import launch_repair as launch

SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
LOCAL = ((1,), (2,))
CONTROL = ((6,), (7,))
PENALTY = 900
SCALE = 100_000_000
FOLDS = 8


def design(words, offsets=LOCAL):
    """One main term per tooth plus pointwise products around the ring."""
    words = list(words)
    if not words:
        raise ValueError("Empty drawing list")
    for word in words:
        launch.screen.number(word)
    digits = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8).reshape(-1, 16) - 48
    terms = np.asarray(SIGNS, dtype=np.int8)[digits]
    columns = [terms.reshape(len(terms), 48)]
    if (
        type(offsets) is not tuple
        or len(offsets) > 8
        or any(
            type(v) is not tuple
            or len(v) not in (1, 2)
            or any(type(k) is not int or not 1 <= k <= 8 for k in v)
            or v != tuple(sorted(set(v)))
            for v in offsets
        )
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("Expected distinct offsets measured around sixteen teeth")
    for row in offsets:
        col = terms
        for step in row:
            other = np.roll(terms, -step, axis=1)
            col = (col[:, :, :, None] * other[:, :, None, :]).reshape(len(terms), 16, -1)
        columns.append(col.reshape(len(terms), -1))
    return np.concatenate(columns, axis=1)


def differences(words, offsets=LOCAL):
    """Return 48 sparse changes per drawing in the original action order."""
    from scipy.sparse import csr_matrix

    words = list(words)
    drawings = [v for w in words for v in launch.edits(w)]
    matrix = design(drawings, offsets).reshape(len(words), 49, -1)
    changes = matrix[:, 1:] - matrix[:, :1]
    return csr_matrix(changes.reshape(len(words) * 48, -1), dtype=np.float64)


def fit(gram, rhs, penalty):
    if (
        type(penalty) is not int
        or penalty < 1
        or gram.shape != (len(rhs), len(rhs))
        or rhs.shape != (len(gram),)
        or not np.array_equal(gram, gram.T)
        or not np.isfinite(rhs).all()
        or not np.isfinite(gram).all()
    ):
        raise ValueError("Invalid ridge equations")
    mat = gram + penalty * np.eye(len(rhs))
    coef = np.linalg.solve(mat, rhs)
    if not np.isfinite(coef).all() or np.max(np.abs(coef)) > 128:
        raise ValueError("Invalid tooth coefficients")
    fixed = np.rint(SCALE * coef).astype(np.int64)
    # Bound the equation residual due to rounding each coefficient to 1/(2*SCALE).
    if np.any(np.abs(mat @ (fixed / SCALE) - rhs) > np.abs(mat).sum(1) * 0.5001 / SCALE + 1e-8):
        raise ValueError("Changed fit or quantization error")
    return fixed


@dataclass(frozen=True)
class Prior:
    offsets: tuple
    weights: tuple[int, ...]

    def __post_init__(self):
        if (
            len(self.weights) != design(["0" * 16], self.offsets).shape[1]
            or type(self.weights) is not tuple
            or any(type(v) is not int or abs(v) > 128 * SCALE for v in self.weights)
        ):
            raise ValueError("Invalid tooth weights")

    def scores(self, words):
        """All integer operations after the fit. No movement labels required."""
        words = list(words)
        x = design((v for w in words for v in launch.edits(w)), self.offsets)
        scores = (x @ np.asarray(self.weights, dtype=np.int64)).reshape(len(words), 49)
        return scores[:, 1:] - scores[:, :1]


def solve(words, change, offsets=LOCAL, penalty=PENALTY, *, validate=True):
    """Fit using training groups only. All 49 variants of a draft stay in one fold."""
    if (
        len(set(words)) != len(words)
        or len(words) % FOLDS
        or len(words) < FOLDS
        or change.shape != (len(words), 48)
        or change.dtype != np.int64
        or np.min(change) < -128
        or np.max(change) > 128
    ):
        raise ValueError("Expected distinct full groups and signed launch gains")
    a = differences(words, offsets)
    z = change.reshape(-1)
    gram = (a.T @ a).toarray()
    rhs = a.T @ z
    full = Prior(offsets, tuple(fit(gram, rhs, penalty).tolist()))
    if not validate:
        return full, None
    result = np.empty(a.shape[0], dtype=np.int64)
    groups = np.repeat(np.arange(len(words)) % FOLDS, 48)
    for j in range(FOLDS):
        mask = groups == j
        left = a[mask]
        coef = fit(gram - (left.T @ left).toarray(), rhs - left.T @ z[mask], penalty)
        # A sparse row contains only 0 and ±2. Integer sums are exact below 2**53.
        pred = left @ coef
        if np.any(np.abs(pred) >= 2**53) or np.any(np.rint(pred) != pred):
            raise ValueError("Expected exact contrasts")
        result[mask] = pred.astype(np.int64)
    return full, result.reshape(len(words), 48)


def table(words, change):
    """The original positive-gain table, withholding a full fold at a time."""
    if len(words) != launch.TRAIN or change.shape != (len(words), 48):
        raise ValueError("Expected the original training draws")
    original = np.array([list(map(int, word)) for word in words])
    old = np.repeat(original, 3, axis=1)
    digit = np.arange(48) % 3
    new = digit + (digit >= old)
    kind = np.arange(48) // 3 * 16 + old * 4 + new
    output = np.empty(len(words), dtype=np.int64)
    for fold in range(FOLDS):
        held = np.arange(len(words)) % FOLDS == fold
        bins = kind[~held].ravel()
        totals = np.bincount(bins, weights=np.maximum(change[~held], 0).ravel(), minlength=256)
        count = np.bincount(bins, minlength=256)
        codes = kind[held]
        if np.min(count[codes]) < 1:
            raise ValueError("A substitution was not seen during training")
        output[held] = np.argmax(totals[codes] / count[codes], axis=1)
    return output
