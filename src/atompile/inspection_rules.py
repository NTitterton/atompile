"""Estimate which passing launch will be lost under a particular tooth substitution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import protected_starts as p

ROWS, N, MOVES = 49, 128, 48
NTRAIN = 2560
SHRINK = 20
SCALE = p.model.SCALE
SMALL = 0.025
RIDGE = 25


def check(words, states, train):
    n = len(words)
    expected = (n, ROWS, N) if train else (n, N)
    if (
        not 0 < n <= NTRAIN
        or len(set(words)) != n
        or states.shape != expected
        or states.dtype != np.uint8
        or np.max(states) > 2
        or not np.all((states[:, 0] if train else states).any(-1))
    ):
        raise ValueError(
            "Need distinct drafts with three launch states and at least one passing start"
        )
    for w in words:
        p.s.number(w)


def keys(words):
    """All physical changes and the changes in the opposite direction."""
    groups = [p.keys(words[i : i + 512]) for i in range(0, len(words), 512)]
    return tuple(np.concatenate(parts, axis=0) for parts in zip(*groups, strict=True))


def flags(passed, reserve):
    """One means a working start, two means it also clears the tighter checks."""
    if (
        passed.dtype != bool
        or reserve.dtype != bool
        or passed.shape != reserve.shape
        or passed.shape[-1:] != (N,)
        or (reserve & ~passed).any()
    ):
        raise ValueError("A margin requires a passing start")
    return passed.astype(np.uint8) + reserve


def changes(states):
    before = states[:, :1] > 0
    after = states[:, 1:] > 0
    return before & ~after, ~before & after


@dataclass(frozen=True)
class Rates:
    """Arrays have axes (physical substitution, current status, start)."""

    seen: np.ndarray
    flipped: np.ndarray

    def __post_init__(self):
        if (
            self.seen.shape != (256, 3, N)
            or self.flipped.shape != self.seen.shape
            or self.seen.dtype != np.int64
            or self.flipped.dtype != np.int64
            or np.any(self.seen < self.flipped)
            or np.any(self.flipped < 0)
            or np.any(self.seen > NTRAIN)
            or np.any(np.ptp(self.seen.sum(1), axis=1))
        ):
            raise ValueError("Invalid exposure or transition counts")

    def risks(self, shrink=SHRINK):
        """For failures use the chance of gaining a pass. For passes use the chance of losing it."""
        if type(shrink) not in (int, float) or not 0 <= shrink <= 1000:
            raise ValueError("Unexpected margin pooling")
        seen, lost = self.seen, self.flipped
        ordinary = lost[:, 1:].sum(1) / (seen[:, 1:].sum(1) + p.ADD)
        detailed = (lost[:, 1:] + shrink * ordinary[:, None, :]) / np.maximum(
            1, seen[:, 1:] + shrink
        )
        recovery = lost[:, 0] / (seen[:, 0] + p.ADD)
        return ordinary, detailed[:, 0], detailed[:, 1], recovery

    def conditional(self, words, seen, *, rich=True, shrink=SHRINK):
        check(words, seen, False)
        if len(words) > 512:
            raise ValueError("Limit risk arrays to 512 drafts")
        ids = keys(words)[0]
        simple, thin, extra, recovery = self.risks(shrink)
        if np.any(self.seen.sum(1)[ids, 0] == 0):
            raise ValueError("Unobserved substitution")
        live = seen[:, None, :]
        loss = np.where(live == 2, extra[ids], thin[ids]) if rich else simple[ids]
        return np.where(live > 0, loss, 0.0), np.where(live == 0, recovery[ids], 0.0)


def estimate(words, states):
    """Read an exchange in both directions, using the status at the starting end."""
    check(words, states, True)
    fwd, rev = keys(words)
    seen = np.zeros((256, 3, N), dtype=np.int64)
    flips = np.zeros_like(seen)
    for i in range(0, len(words), 128):
        sl = slice(i, i + 128)
        src, dst = states[sl, :1], states[sl, 1:]
        start = np.broadcast_to(src, dst.shape)
        switch = (start > 0) != (dst > 0)
        for key, current in ((fwd[sl], start), (rev[sl], dst)):
            ids = key.reshape(-1)
            for status in range(3):
                subset = current == status
                np.add.at(seen[:, status], ids, subset.reshape(-1, N))
                np.add.at(flips[:, status], ids, (subset & switch).reshape(-1, N))
    return Rates(seen, flips)


def quantize(value):
    """Use fixed-point scores for sorting and cross-process comparisons."""
    if not np.isfinite(value).all() or (np.abs(value) > 4096).any():
        raise ValueError("Nonfinite or extreme score")
    return np.rint(value * SCALE).astype(np.int64)


def protection(loss, gain, geometric):
    """Estimate the probability of recovering any failure without losing any pass."""
    if (
        loss.shape != gain.shape
        or loss.shape != (len(loss), MOVES, N)
        or geometric.shape != loss.shape[:2]
        or geometric.dtype != np.int64
        or (loss * gain != 0).any()
        or (loss < 0).any()
        or (gain < 0).any()
        or (loss > 1).any()
        or (gain > 1).any()
    ):
        raise ValueError("Mismatched risk, recovery and launch gain estimates")
    cost = np.log(np.maximum(p.FLOOR, 1.0 - loss)).sum(2)
    chance = 1.0 - (1.0 - gain).prod(2)
    return quantize(cost + np.log(np.maximum(p.FLOOR, chance)) + p.MULT * (geometric / SCALE))


def describe(words, seen, rich):
    """One-hot cuts and the original pass mask, optionally adding reserve flags."""
    check(words, seen, False)
    if type(rich) is not bool:
        raise ValueError("Pass or margin control required")
    cuts = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8) - 48
    fields = [np.eye(4)[cuts].reshape(len(words), 64), seen > 0]
    if rich:
        fields.append(seen == 2)
    return np.column_stack(fields)


@dataclass(frozen=True)
class Regression:
    xmean: np.ndarray
    ymean: np.ndarray
    weight: np.ndarray
    rich: bool

    def predict(self, words, status):
        x = describe(words, status, self.rich)
        return (x - self.xmean) @ self.weight + self.ymean


def correct(words, states, rates, rich=True, penalty=RIDGE, *, scale="ratio"):
    """Fit residual vulnerability across all edits. Never supply a replacement label at prediction."""
    check(words, states, True)
    if type(penalty) is not int or not 0 < penalty <= 1000 or scale not in ("ratio", "excess"):
        raise ValueError("Expected a positive ridge penalty and a registered target")
    x = describe(words, states[:, 0], rich)
    y = []
    for i in range(0, len(words), 256):
        here = slice(i, i + 256)
        obs = states[here, 0]
        before = rates.conditional(words[here], obs, rich=rich)[0].mean(1)
        after = changes(states[here])[0].mean(1)
        if scale == "ratio":
            target = np.log(after + SMALL) - np.log(before + SMALL)
        else:
            target = 15 * (after - before)
        y.append(np.where(obs > 0, target, 0.0))
    delta = np.concatenate(y)
    u = x - x.mean(0)
    weight = np.linalg.solve(u.T @ u + penalty * np.eye(u.shape[1]), u.T @ delta)
    return Regression(x.mean(0), delta.mean(0), weight, rich)


def top(scores, status):
    """A probe is legal only if that exact start worked on the unmodified machine."""
    if (
        scores.shape != (len(status), MOVES, N)
        or not np.isfinite(scores).all()
        or status.shape != (len(status), N)
        or status.dtype != np.uint8
        or (status > 2).any()
        or not (status > 0).any(1).all()
    ):
        raise ValueError("Need finite scores and eligible probes")
    return np.where(status[:, None] > 0, scores, -np.inf).argmax(2)


def hits(lost, indices):
    if (
        indices.shape != (len(lost), MOVES)
        or indices.dtype != np.int64
        or (indices < 0).any()
        or (indices >= N).any()
        or lost.shape != (*indices.shape, N)
        or lost.dtype != bool
    ):
        raise ValueError("Invalid challenge or loss report")
    return np.take_along_axis(lost, indices[:, :, None], 2)[:, :, 0]
