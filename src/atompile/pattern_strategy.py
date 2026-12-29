"""Numerical reference for the Whole Pattern policies, independent of PyTorch."""

from __future__ import annotations

import math

import numpy as np

from . import pattern_costs as c

game = c.game
ARMS = game.ARMS
DESIGNERS = ("base", *(f"{role}-{s}" for s in game.SEEDS for role in ARMS[:3]))
TESTERS = tuple(f"tester-{s}" for s in game.SEEDS)
SCALE = c.ANGLES * c.SCALE**2
FINE = (c.ILLEGAL / c.SCALE) ** 2


def label(seed, role):
    if seed not in game.SEEDS or role not in ARMS:
        raise ValueError("Wrong training seed or role")
    return f"{role}-{seed}"


def order(cfg, n, seed, epoch, supervised):
    count = cfg["batch"]
    repeat = cfg["supervised_epochs" if supervised else "game_epochs"]
    if (
        seed not in game.SEEDS
        or not 0 <= epoch < repeat
        or n < 1
        or n % count
        or type(supervised) is not bool
    ):
        raise ValueError("Unexpected schedule")
    indices = np.random.default_rng([seed, int(supervised), epoch]).permutation(n)
    return indices.reshape(-1, count)


def digit_table(blocked):
    """Use base-four codes in tooth order, most significant digit first."""
    values = list(sorted(blocked))
    if any(type(k) is not int or not 0 <= k < 4**16 for k in values) or len(set(values)) != len(
        values
    ):
        raise ValueError("Invalid balance exclusions")
    out = np.asarray(values, dtype=np.int64)
    return (out[:, None] >> (2 * np.arange(15, -1, -1))) & 3


def choice(values):
    if values.ndim != 3 or values.shape[1:] != (16, 4) or not np.isfinite(values).all():
        raise ValueError("Expected finite cut logits at sixteen positions")
    return ["".join(map(str, row)) for row in values.argmax(-1).tolist()]


def attack(values, baseline):
    if values.shape != baseline.shape or values.ndim != 2 or values.shape[1] != 8:
        raise ValueError("Expected all eight tester codes")
    # Subtract in the recorded logit dtype before widening.
    actual = values.astype(np.float32) - baseline.astype(np.float32)
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite tester residuals")
    return actual.astype(np.float64)


def logp(z):
    x = z.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def distribution(lp, digits):
    """Exact marginals of the 16 four-tooth windows and full-pattern imbalance."""
    if (
        lp.ndim != 3
        or lp.shape[1:] != (16, 4)
        or digits.ndim != 2
        or digits.shape[1] != 16
        or digits.dtype.kind not in "iu"
        or (digits < 0).any()
        or (digits > 3).any()
    ):
        raise ValueError("Wrong probability table or balance digits")
    group = np.zeros((len(lp), 16, 256), dtype=float)
    excluded = np.zeros((len(lp), len(digits)), dtype=float)
    for k in range(4):
        group += lp[:, c.WIN[:, k, None], c.LETTERS[None, :, k]]
    for i in range(16):
        excluded += lp[:, i, digits[:, i]]
    group = np.exp(group)
    excluded = np.exp(excluded).sum(1)
    if not (
        np.isfinite(group).all()
        and np.allclose(group.sum(-1), 1, rtol=0, atol=1e-12)
        and np.isfinite(excluded).all()
        and np.all(excluded <= 1 + 1e-12)
    ):
        raise ValueError("Invalid window probabilities")
    return group, excluded


def reference(z, tiles, supervised, tester, digits, cfg):
    """Return one objective per game. Tiles use original integer squared torque ticks."""
    n = len(z)
    if (
        tiles.shape != (n, 8, 16, 256)
        or tiles.dtype != np.int64
        or z.shape != (n, 16, 4)
        or supervised.shape != z.shape
        or tester.shape != (n, 8)
    ):
        raise ValueError("Invalid game batch")
    lp, lq = logp(z), logp(tester)
    group, illegal = distribution(lp, digits)
    pay = np.einsum("nijk,njk->ni", tiles, group) / SCALE + FINE * illegal[:, None]
    expected = (np.exp(lq) * pay).sum(1)
    kl = (np.exp(lp) * (lp - logp(supervised))).sum(2).mean(1)
    pressure = (np.exp(lq) * (lq + math.log(8))).sum(1)
    return dict(
        loss=expected + cfg["designer_kl"] * kl,
        tester_loss=-expected + cfg["tester_kl"] * pressure,
        reward=-expected,
        kl=kl,
        tester_kl=pressure,
        illegal=illegal,
    )


def cross_entropy(z, actions):
    if z.shape != (len(actions), 16, 4) or actions.shape != (len(z), 16):
        raise ValueError("Unexpected supervised batch")
    return -np.take_along_axis(logp(z), actions[:, :, None], axis=-1)[:, :, 0].mean(1)


def describe(z, actions, tiles, blocked):
    words = choice(z)
    n = len(words)
    if actions.shape != (n, 16) or tiles.shape != (n, 8, 16, 256):
        raise ValueError("Different training table")
    codes = np.array([c.selected(word) for word in words])
    banned = np.array([game.read(word) in blocked for word in words])
    index = np.arange(n)
    loss = tiles[index[:, None], :, np.arange(16)[None, :], codes].sum(1)
    if loss.shape != (n, 8):
        raise ValueError("Incorrect window indexing")
    paid = loss / SCALE + FINE * banned[:, None]
    same = z.argmax(-1) == actions
    return dict(
        frequency=np.bincount(z.argmax(-1).ravel(), minlength=4).tolist(),
        patterns=len(set(words)),
        illegal=int(banned.sum()),
        matched=int(same.sum()),
        all_matched=int(same.all(axis=1).sum()),
        mean=float(paid.mean()),
        worst_mean=float(paid.max(axis=1).mean()),
    )
