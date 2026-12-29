"""Numerical controls and a CPU reference for the factorized chain policy."""

from __future__ import annotations

import math

import numpy as np

from . import exchange_panels as t

api = t.api
WIDTH = api.MAX_CHAINS


def split(order, seed, epoch, pre, cfg):
    """Order of complete minibatches and the unpadded tail."""
    indices = np.asarray(order)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or (indices < 0).any()
        or len(set(indices.tolist())) != len(indices)
        or seed not in t.SEEDS
        or type(pre) is not bool
        or not 0 <= epoch < cfg["supervised_epochs" if pre else "game_epochs"]
    ):
        raise ValueError("Invalid schedule")
    values = np.random.default_rng([seed, int(pre), epoch]).permutation(indices)
    size = cfg["batch"]
    return [values[k : k + size] for k in range(0, len(values), size)]


def supervised(gains):
    """Every action tied for the largest minimum gain receives equal mass."""
    x = t.validate(gains, len(gains))
    weakest = x[:, :8].min(axis=1)
    winners = weakest == weakest.max()
    return winners, float(winners.sum()) < len(x)


def logsoftmax(z):
    if z.ndim != 1 or not len(z) or not np.all(np.isfinite(z)):
        raise ValueError("Expected finite action scores")
    centered = z.astype(np.float64) - np.max(z)
    return centered - np.log(np.exp(centered).sum())


def joint(chains, pairs, reverse=False):
    """Sum chain scores in physical edge order. Reverse presentation once."""
    z = np.asarray(chains, dtype=np.float64)
    ids = np.asarray(pairs)
    if (
        z.ndim != 1
        or not 2 <= len(z) <= WIDTH
        or not np.isfinite(z).all()
        or ids.ndim != 2
        or ids.shape[1] != 2
        or not len(ids)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() >= len(z)
        or np.any(ids[:, 0] == ids[:, 1])
        or type(reverse) is not bool
    ):
        raise ValueError("Bad chain score or pair")
    if reverse:
        z = z[::-1]
    return z[ids[:, 0]] + z[ids[:, 1]]


def logits(row, values):
    return joint(values[: len(row["chains"])], row["pairs"])


def metrics(row, gains, z, cfg, anchor=None, tester=None):
    """Scalar evaluation from legal moves only, independent of GPU layouts."""
    lp = logsoftmax(logits(row, z))
    p = np.exp(lp)
    if len(gains) != len(p):
        raise ValueError("Wrong number of rewards")
    if anchor is None:
        good, active = supervised(gains)
        if not active or tester is not None:
            raise ValueError("Empty supervision or unexpected tester")
        return dict(loss=-float(lp[good].mean()))
    la = logsoftmax(logits(row, anchor))
    attack = np.zeros(8) if tester is None else np.asarray(tester, dtype=np.float64)
    if attack.shape != (8,):
        raise ValueError("Wrong number of sectors")
    lq = logsoftmax(attack)
    q = np.exp(lq)
    v = t.validate(gains, len(p))[:, :8]
    w = v / (2000.0 + np.abs(v))
    w[v == t.FAILED] = -1
    pay = float(p @ ((w.min(axis=1) + w @ q) / 2))
    kl = float(p @ (lp - la))
    out = dict(loss=-pay + cfg["designer_kl"] * kl, reward=pay, kl=kl)
    if tester is not None:
        cost = float(q @ (lq + math.log(8)))
        out.update(tester_loss=pay + cfg["tester_kl"] * cost, tester_kl=cost)
    return out


def choices(rows, z, view="original"):
    if view not in t.VIEWS or len(z) != len(rows):
        raise ValueError("Unexpected presentation")
    return [
        int(joint(z[i, : len(row["chains"])], row["pairs"], view == "reverse").argmax())
        for i, row in enumerate(rows)
    ]


def test_logits(raw, base):
    if raw.shape != base.shape or raw.ndim != 2 or raw.shape[1] != 8:
        raise ValueError("Missing opponent readout")
    out = raw.astype(np.float32) - base.astype(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Invalid tester logits")
    return out.astype(np.float64)


def describe(rows, gains, z):
    actions = choices(rows, z)
    picked = np.asarray([m[i, :8] for m, i in zip(gains, actions, strict=True)])
    k = picked.min(axis=1)
    return dict(
        rows=len(actions),
        mean_worst=float(t.bounded(k).mean()),
        median_gain_ppm=float(np.median(k)),
        unresolved=int((k == t.FAILED).sum()),
        passed=int((k >= 2000).sum()),
        oracle_match=sum(
            int(m[:, :8].min(axis=1).max() == min_gain)
            for m, min_gain in zip(gains, k, strict=True)
        ),
    )


def endpoint(chain):
    n, units, r, z, level = api.fields(chain)
    angle = units * math.pi / 36
    return (n, math.sin(angle), math.cos(angle), r, z, level, 2 ** (level / 32) - 1)


def features(row):
    if not row["pairs"]:
        raise ValueError("Expected a nonempty inventory")
    sites = np.asarray([endpoint(ch) for ch in row["chains"]], dtype=np.float64)
    i, j = np.asarray(row["pairs"]).T
    a, b = sites[i], sites[j]
    return np.column_stack(
        (
            a,
            b,
            b[:, 1] * a[:, 2] - b[:, 2] * a[:, 1],
            b[:, 2] * a[:, 2] + b[:, 1] * a[:, 1],
            np.abs(b[:, 3:5] - a[:, 3:5]),
        )
    )


def linear(rows, gains):
    """Each parent contributes unit total weight. Leave the intercept unpenalized."""
    if not rows or len(rows) != len(gains):
        raise ValueError("Missing training data")
    x = np.concatenate([features(r) for r in rows])
    y = np.concatenate(
        [
            t.bounded(t.validate(m, len(r["pairs"]))[:, :8].min(axis=1))
            for r, m in zip(rows, gains, strict=True)
        ]
    )
    n = np.asarray([len(r["pairs"]) for r in rows])
    weights = np.repeat(1.0 / n, n)
    center = weights @ x / len(n)
    bias = float(weights @ y / len(n))
    keep = x.max(axis=0) > x.min(axis=0)
    x -= center
    scale = np.sqrt(weights @ np.square(x) / len(n))
    scale[~keep] = 1.0
    x[:, ~keep] = 0.0
    x /= scale
    beta = np.linalg.solve(
        x.T @ (weights[:, None] * x) + np.eye(x.shape[1]), x.T @ (weights * (y - bias))
    )
    if x.shape[1] != 18 or not np.all(np.isfinite(beta)):
        raise ValueError("Invalid ridge fit")
    return dict(intercept=bias, center=center.tolist(), scale=scale.tolist(), slopes=beta.tolist())


def recommend(row, coeff):
    x = features(row)
    estimates = np.asarray([c[-1] for c in row["chains"]], dtype=np.int64)
    i, j = np.asarray(row["pairs"]).T
    rough = estimates[j] - estimates[i]
    bins = x[:, 13] - x[:, 6]
    predicted = coeff["intercept"] + ((x - coeff["center"]) / coeff["scale"]) @ coeff["slopes"]
    if not np.isfinite(predicted).all():
        raise ValueError("Invalid linear scores")
    return dict(
        first=0,
        estimate=int(rough.argmax()),
        binned=int(bins.argmax()),
        linear=int(predicted.argmax()),
    )


def controls(train, gains, test):
    coeff = linear(train, gains)
    picks = [recommend(row, coeff) for row in test]
    return coeff, {k: [pick[k] for pick in picks] for k in t.CONTROLS}
