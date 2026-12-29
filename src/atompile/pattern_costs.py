"""Read, combine and optimize all local signed Whole Pattern measurements.

The compact payload at one mounting has 256 unsigned 16-bit tooth masks
followed by signed 32-bit readings, all little endian. The last dimension
lists torque conditions. Within one mask, ascending tooth indices select
successive base-four digits with the last (largest) site varying fastest.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import whole_pattern as game

N = game.N
ring = game.ring
ANGLES = 256
TICKS = 1000
CLIP = 3000 * TICKS
MISS = 6000 * TICKS
ILLEGAL = MISS
SCALE = 200 * TICKS
DENOM = ANGLES * TICKS**2
MIN = -(2**31)
MAX = 10**9
WIN = np.array([[(i + j) % N for j in range(4)] for i in range(N)])
LETTERS = np.array([[i >> k & 3 for k in (6, 4, 2, 0)] for i in range(256)])
WINDOWS = [tuple(map(int, row)) for row in WIN]


def encode(x):
    if type(x) is int and -MAX <= x <= MAX:
        return x
    if x in game.STOPS:
        return MIN + game.STOPS.index(x)
    raise ValueError("Invalid reading")


def valid(a):
    if (
        a.dtype.kind != "i"
        or a.size == 0
        or not (((a >= -MAX) & (a <= MAX)) | ((a >= MIN) & (a < MIN + len(game.STOPS)))).all()
    ):
        raise ValueError("Out-of-range ticks or stop codes")


def square(ticks):
    valid(ticks)
    a = np.where(ticks < -MAX, MISS, np.clip(ticks, -CLIP, CLIP)).astype(np.int64)
    return a * a


@lru_cache(maxsize=4096)
def expansion(sites):
    if (
        len(sites) > 4
        or tuple(sorted(set(sites))) != sites
        or any(type(i) is not int or not 0 <= i < N for i in sites)
    ):
        raise ValueError("Invalid local scope")
    for j, window in enumerate(WINDOWS):
        if set(sites).issubset(window):
            key = np.zeros(256, dtype=np.int64)
            for i in sites:
                key = 4 * key + LETTERS[:, window.index(i)]
            key.flags.writeable = False
            return j, key
    raise ValueError("Expected four consecutive teeth or fewer")


def block(mask):
    sites = tuple(j for j in range(N) if mask >> j & 1)
    expansion(sites)
    return sites


def header(sites):
    if len(sites) != ANGLES:
        raise ValueError("Need all 256 angles")
    masks = []
    for scope in sites:
        expansion(scope)
        masks.append(sum(1 << k for k in scope))
    return np.array(masks, dtype="<u2").tobytes()


def torques(part):
    if part == "pilot":
        return (925, -925)
    if part not in game.PARTS:
        raise ValueError("Wrong partition")
    return game.levels(game.LOAD[part], game.BANDS[part] + 3)


@dataclass(frozen=True)
class Panel:
    part: str
    sites: tuple
    ticks: np.ndarray

    def __post_init__(self):
        header(self.sites)
        n = sum(4 ** len(s) for s in self.sites)
        if self.ticks.shape != (n, len(torques(self.part))) or self.ticks.dtype != np.dtype("<i4"):
            raise ValueError("Wrong response count or data type")
        valid(self.ticks)
        self.ticks.flags.writeable = False

    def pack(self):
        return header(self.sites) + self.ticks.tobytes(order="C")

    @classmethod
    def unpack(cls, part, raw):
        if type(raw) is not bytes or not ANGLES * 2 < len(raw) <= ANGLES * (
            2 + 4 * 256 * len(torques(part))
        ):
            raise ValueError("Wrong payload length")
        masks = np.frombuffer(raw, dtype="<u2", count=ANGLES)
        sites = tuple(block(int(m)) for m in masks)
        ticks = np.frombuffer(raw, dtype="<i4", offset=ANGLES * 2)
        return cls(part, sites, ticks.reshape(-1, len(torques(part))))

    def blocks(self):
        k = 0
        for scope in self.sites:
            n = 4 ** len(scope)
            yield scope, self.ticks[k : k + n]
            k += n

    def at(self, word):
        x = ring.digits(game.read(word))
        return np.stack([y[ring.index(x[i] for i in scope)] for scope, y in self.blocks()])

    def info(self):
        return dict(
            readings=self.ticks.size,
            scopes={str(i): n for i, n in sorted(Counter(map(len, self.sites)).items())},
            stops={k: int((self.ticks == MIN + i).sum()) for i, k in enumerate(game.STOPS)},
            clipped=int(
                (((self.ticks < -CLIP) & (self.ticks >= -MAX)) | (self.ticks > CLIP)).sum()
            ),
        )

    def sums(self):
        # At most 256 * 6000000**2 = 9.216e15 per cell.
        costs = {}
        for scope, values in self.blocks():
            if scope not in costs:
                costs[scope] = np.zeros(values.shape, dtype=np.int64)
            costs[scope] += square(values)
        return costs


def windows(sums):
    """Collapse into a fixed four-site representation for exact marginalization."""
    n = next(iter(sums.values())).shape[1]
    if not 1 <= n <= 38:
        raise ValueError("Wrong number of applied loads")
    out = np.zeros((n, N, 256), dtype=np.int64)
    cap = 0
    for scope, values in sums.items():
        j, key = expansion(scope)
        if values.shape != (4 ** len(scope), n) or values.dtype != np.int64 or np.any(values < 0):
            raise ValueError("Invalid local losses")
        cap += int(values.max())
        if cap > ANGLES * MISS**2:
            raise ValueError("Possible overflow in window")
        out[:, j] += values[key].T
    return out


def selected(word):
    seq = np.array(ring.digits(game.read(word)))
    return seq[WIN] @ np.array([64, 16, 4, 1])


def band(values, i):
    if len(values) not in (36, 38):
        raise ValueError("No bands in the nominal pilot")
    s = 2 * game.integer(i, len(values) // 2 - 3)
    return values[s : s + 8]


def summed(terms, band_id):
    # Keep Python integers on the subsequent cross-placement sum.
    return {scope: band(values.T, band_id).sum(axis=0).tolist() for scope, values in terms.items()}


def merged(all_terms):
    result = {}
    for terms in all_terms:
        for scope, vec in terms.items():
            if scope in result:
                result[scope] = [a + b for a, b in zip(result[scope], vec, strict=True)]
            else:
                result[scope] = list(vec)
    if not result:
        raise ValueError("No losses")
    return result


def optimum(terms, blocked, period=16, reverse=False):
    if not terms:
        raise ValueError("No costs")
    factors = [ring.Factor(scope, tuple((0, x) for x in v)) for scope, v in sorted(terms.items())]
    for skipped, (_, cost, key) in enumerate(ring.ordered(factors, period, reverse)):
        if key not in blocked:
            return dict(word=game.name(key), cost=cost, skipped=skipped)
    raise ValueError("No balanced solution")


def per_load(ticks, illegal):
    """The objective and unpenalized squared ticks. Keep unclipped diagnostics distinct."""
    if (
        type(illegal) is not bool
        or ticks.ndim != 2
        or ticks.shape[1] != 8
        or len(ticks) not in (256, 512)
    ):
        raise ValueError("Need one turn and eight loads")
    cost = square(ticks).sum(axis=0) + int(illegal) * len(ticks) * ILLEGAL**2
    raw = ticks.astype(np.int64)
    missed = raw < -MAX
    clipped = (abs(raw) > CLIP) & ~missed
    n = missed.sum(axis=0)
    # The worst possible unpenalized sum can exceed signed 64 bits.
    unbounded = [
        sum(int(x) ** 2 for x in v) if m == 0 else None for m, v in zip(n, raw.T, strict=True)
    ]
    return dict(
        cost=cost.tolist(),
        missed=n.tolist(),
        unclipped=unbounded,
        clipped=clipped.sum(axis=0).tolist(),
        illegal=illegal,
    )


def at_band(panel, word, i, blocked):
    return per_load(band(panel.at(word).T, i).T, game.read(word) in blocked)
