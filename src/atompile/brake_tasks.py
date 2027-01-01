"""Recover the full training game and fit controls without any test labels."""

from __future__ import annotations

import base64
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from pathlib import Path

import numpy as np

from . import brake_players as p
from . import brake_scores as score
from .fetch import digest

d = p.d
SHAPE = (p.TRAIN, p.COLS, p.COLS)
UNIT = 1_000_000
RIDGE = 16


def pack(data):
    if (
        not isinstance(data, np.ndarray)
        or data.shape != SHAPE
        or data.dtype != np.int64
        or data.min() < 0
        or data.max() > p.DIVISOR
    ):
        raise ValueError("Invalid training payoffs")
    return base64.b64encode(data.astype("<u4").tobytes()).decode("ascii")


def unpack(raw):
    if type(raw) is not str or len(raw) != 4 * ((4 * p.TRAIN * p.COLS**2 + 2) // 3):
        raise ValueError("Wrong training matrix length")
    a = np.frombuffer(base64.b64decode(raw, validate=True), "<u4").astype(np.int64).reshape(SHAPE)
    if pack(a) != raw:
        raise ValueError("Noncanonical payoffs")
    return a


def load_rows(split, design, pin, drafts, vote=None):
    if split not in d.PANELS or (split == "train") != (vote is None):
        raise ValueError("Expected training data alone or a committed vote")
    target = d.REPORTS[split]
    head = d.read(target, pin)
    words = d.names(drafts, split)
    if (
        head["protocol"] != d.PIN
        or head["split"] != split
        or head["design"] != design
        or head["version"] != "brake-trials-1"
        or head["words"] != d.stamp(words)
        or head["ballot"] != vote
        or head["repeats"] != len(words) * 640
    ):
        raise ValueError("Trials for different drawings")
    data = d.read(d.archive(target), head["archive"], d.ARCHIVE, packed=True)
    if d.stamp(data) != head["payload"]:
        raise ValueError("Different launch labels")
    rows = score.population(words, data)
    if score.summary(rows) != head["totals"]:
        raise ValueError("Training or evaluation totals changed")
    return rows


def matrix(drafts, rows):
    values = [[rows[w].totals() for w in d.choices(draft)] for draft in drafts]
    a = np.array(values, dtype=np.int64)
    if a.shape != (len(drafts), 16, 16) or not len(drafts) or a.min() < 0 or a.max() > p.DIVISOR:
        raise ValueError("Incomplete game")
    return a


def triples(words):
    """Count every length-three cyclic tile in its actual orientation."""
    if not words:
        raise ValueError("Empty training list")
    x = np.array([d.s.number(w) for w in words], np.int64)[:, None]
    digits = x >> (2 * np.arange(15, -1, -1)) & 3
    ids = 16 * np.roll(digits, 1, axis=1) + 4 * digits + np.roll(digits, -1, axis=1)
    out = np.zeros((len(words), 64), np.int64)
    np.add.at(out, (np.arange(len(words))[:, None], ids), 1)
    return out


def coefficients(gram, b):
    """Use the same rounding on hosts with different binary64 BLAS libraries."""
    n = len(b)
    with localcontext() as ctx:
        ctx.prec = 60
        ctx.rounding = ROUND_HALF_EVEN
        a = [
            [Decimal(int(v)) for v in row] + [Decimal(int(target))]
            for row, target in zip(gram, b, strict=True)
        ]
        # Ridge makes every leading submatrix positive definite.
        for i in range(n):
            if a[i][i] <= 0:
                raise ValueError("Ridge term is missing")
            for j in range(i + 1, n):
                scale = a[j][i] / a[i][i]
                for k in range(i + 1, n + 1):
                    a[j][k] -= scale * a[i][k]
        answer = [Decimal(0)] * n
        for i in reversed(range(n)):
            answer[i] = (a[i][-1] - sum(a[i][k] * answer[k] for k in range(i + 1, n))) / a[i][i]
        return np.array([round(v * UNIT) for v in answer], np.int64)


def fit(weights, values):
    n = len(values)
    if (
        not n
        or weights.shape != (n, p.COLS, 64)
        or weights.dtype != np.int64
        or values.shape != (n, p.COLS)
        or values.dtype != np.int64
        or np.any(weights < 0)
        or np.any(weights.sum(2) != 16)
        or np.any(values < 0)
        or np.any(values > 128 * d.SCALE)
    ):
        raise ValueError("Wrong centered regression inputs")
    # Subtract the question mean exactly, keeping factor 16 on both sides.
    x = (16 * weights - weights.sum(1, keepdims=True)).reshape(-1, 64)
    y = (16 * values - values.sum(1, keepdims=True)).ravel()
    gram = x.T @ x + np.eye(64, dtype=np.int64) * (16**2 * RIDGE)
    b = x.T @ y
    result = coefficients(gram, b)
    beta = np.linalg.solve(gram, b)
    if (
        not np.isfinite(beta).all()
        or np.max(np.abs(beta)) > 1e10
        or not np.allclose(gram @ beta, b, atol=0.3, rtol=1e-12)
        or not np.allclose(result / UNIT, beta, rtol=1e-11, atol=1.0e-5)
    ):
        raise ValueError("Unresolved triple coefficients")
    return result


def action(v):
    return d.ACTIONS[int(np.argmax(v))]


def train(drafts, table):
    pack(table)
    words = d.names(drafts, "train")
    totals = table.sum(2)
    groups = {pair: np.zeros(16, np.int64) for pair in d.PAIRS}
    for draft, row in zip(drafts, totals, strict=True):
        groups[d.holes(draft)] += row
    return dict(
        unit=UNIT,
        ridge=RIDGE,
        triples=fit(triples(words).reshape(p.TRAIN, 16, 64), totals).tolist(),
        constant=totals.sum(0).tolist(),
        position=[groups[k].tolist() for k in d.PAIRS],
    )


def controls(drafts, model):
    if model["unit"] != UNIT or model["ridge"] != RIDGE:
        raise ValueError("Changed local rule")
    coefficients = np.asarray(model["triples"], np.int64)
    if (
        coefficients.shape != (64,)
        or np.any(coefficients > 10**16)
        or np.any(coefficients < -(10**16))
    ):
        raise ValueError("Invalid local coefficients")
    words = [w for x in drafts for w in d.choices(x)]
    local = (triples(words) @ coefficients).reshape(len(drafts), 16)
    return dict(
        zero=["00"] * len(drafts),
        constant=[action(model["constant"])] * len(drafts),
        position=[action(model["position"][d.PAIRS.index(d.holes(x))]) for x in drafts],
        local=[action(row) for row in local],
    )


def describe(table):
    pack(table)
    credits = table.sum(2)
    oracle = credits.max(1)
    return dict(
        actions=credits.size,
        questions=p.TRAIN,
        unanimous=int((oracle == credits.min(1)).sum()),
        unique=int(((credits == oracle[:, None]).sum(1) == 1).sum()),
        by_action=credits.sum(0).tolist(),
        uniform=float(credits.mean() / (p.DIVISOR * p.COLS)),
        oracle=int(oracle.sum()) / (p.TRAIN * p.DIVISOR * p.COLS),
    )


def create(design, training):
    p.settings()
    drafts = p.design(design)
    rows = load_rows("train", design, training, drafts["train"])
    table = matrix(drafts["train"], rows)
    rules = train(drafts["train"], table)
    return dict(
        version="brake-tasks-1",
        protocol=p.PIN,
        implementation=digest(Path(__file__)),
        rules=digest(Path(p.__file__)),
        scorer=digest(Path(score.__file__)),
        design=design,
        training=training,
        matrix=pack(table),
        summary=describe(table),
        model=rules,
        drafts={k: d.stamp(v) for k, v in drafts.items()},
        controls={k: controls(drafts[k], rules) for k in ("test", "repeat")},
    )


def locked(pin, *, deep=False):
    p.settings()
    doc = d.read(p.TASKS, pin)
    if (
        doc["version"] != "brake-tasks-1"
        or doc["protocol"] != p.PIN
        or doc["rules"] != digest(Path(p.__file__))
        or doc["implementation"] != digest(Path(__file__))
        or doc["scorer"] != digest(Path(score.__file__))
        or d.FIT.is_symlink()
        or digest(d.FIT) != doc["training"]
    ):
        raise ValueError("Training record does not match")
    drafts = p.design(doc["design"])
    table = unpack(doc["matrix"])
    if doc["summary"] != describe(table) or doc["drafts"] != {
        k: d.stamp(v) for k, v in drafts.items()
    }:
        raise ValueError("Altered training summary or drawings")
    if deep and d.encode(create(doc["design"], doc["training"])) != d.encode(doc):
        raise ValueError("Different training payoffs or local controls")
    return doc, drafts, table
