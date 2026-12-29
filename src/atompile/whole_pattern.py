"""The Whole Pattern game. Only the mounting and the loads are visible to each player."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from . import tooth_patterns as ring

N = ring.N
MASKS = (451, 707, 835, 899)
REGISTERS = tuple(range(8))
PARTS = ("train", "test")
STOPS = ("no seat", "endpoint", "no bracket", "unstable", "gap", "phase", "support")
SIZE = {"train": 64, "test": 32}
BANDS = {"train": 16, "test": 15}
PHASE = {"train": 0, "test": 1}
LOAD = {"train": 700, "test": 712}
OFFSETS = {
    "train": (
        (100, 0),
        (70, 210),
        (0, 300),
        (-70, 210),
        (-100, 0),
        (-70, -210),
        (0, -300),
        (70, -210),
    ),
    "test": ((92, 115), (-38, 277), (-92, -115), (38, -277)),
}
# Pairs ordered by magnitude, then positive before negative.
LEVELS = tuple((q, sign) for q in range(4) for sign in (1, -1))
STEP = 25
EXCLUSION = "96879bbe884e1a9cedb9170e69f8800320eae37982df1e7f6b99539992a5cff9"
SEEDS = (2731503, 2731504, 2731505)
ARMS = ("supervised", "direct", "league", "tester")
NOMINAL = {"nominal-uniform": "0" * 16, "nominal-indexed": "3010100233132320"}
PILOT = (81500, -5750, 5, 0)


def integer(v, n):
    if type(v) is not int or not 0 <= v < n:
        raise ValueError("Index out of range")
    return v


def name(k):
    return "".join(str(q) for q in ring.digits(k))


def read(word):
    if type(word) is not str or len(word) != N or set(word) - set("0123"):
        raise ValueError("Expected sixteen surface codes")
    return int(word, 4)


def action(body, tester):
    return read(body), integer(tester, 8)


def placement(part, site):
    if part not in PARTS:
        raise ValueError("Unknown partition")
    offset, register = divmod(integer(site, SIZE[part]), 8)
    dx, dy = OFFSETS[part][offset]
    return 81500 + dx, -5750 + dy, register, PHASE[part]


def levels(first, width=4):
    if (
        type(first) is not int
        or not 700 <= first <= 1150
        or type(width) is not int
        or not 1 <= width <= 19
        or first + STEP * (width - 1) > 1150
    ):
        raise ValueError("Unassigned output torque")
    return tuple((first + STEP * i) * sign for i in range(width) for sign in (1, -1))


@dataclass(frozen=True)
class Request:
    span: int
    axial: int
    register: int
    phase: int
    first: int

    def __post_init__(self):
        if not all(type(v) is int for v in asdict(self).values()) or not (
            81400 <= self.span <= 81600 and -6050 <= self.axial <= -5450
        ):
            raise ValueError("Use integer milliangstrom and the specified envelope")
        integer(self.register, 8)
        integer(self.phase, 2)
        levels(self.first)

    @property
    def loads(self):
        return levels(self.first)

    def distance(self, other):
        if self.register != other.register:
            raise ValueError("Compare requests in one register")
        # Square scaled distance, with common denominator 1500**2.
        return (
            ((self.span - other.span) * 15) ** 2
            + ((self.axial - other.axial) * 5) ** 2
            + ((self.first - other.first) * 4) ** 2
        )


@lru_cache(maxsize=2)
def requests(part):
    if part not in PARTS:
        raise ValueError("Unknown partition")
    return tuple(
        Request(*placement(part, site), LOAD[part] + STEP * band)
        for site in range(SIZE[part])
        for band in range(BANDS[part])
    )


def nearest(q):
    _, k = min(
        (v.distance(q), i) for i, v in enumerate(requests("train")) if v.register == q.register
    )
    return k


def prompt(q):
    if not isinstance(q, Request):
        raise ValueError("Need a mounting and load band")
    torques = " ".join(f"{k}={v:+d}" for k, v in enumerate(q.loads))
    return "\n".join(
        (
            "S8 drives H16. Design all 16 teeth of the hollow follower. A tester chooses one fixed output torque simultaneously.",
            "Equal mass cuts by omitted row. 0 lower+, 1 lower-, 2 upper+, 3 upper-. Limit center shift to 0.05 angstrom.",
            f"Shaft spacing {q.span / 1000:.3f} angstrom, axial offset {q.axial / 1000:.3f}, register {q.register} teeth.",
            f"Take 256 stationary readings every 1/16 input pitch from {q.phase}/32 pitch.",
            f"Tester codes in pN nm: {torques}.",
            "Minimize mean squared input torque error from half the load. Cap error at 3000 pN nm. Count a missing pose as 6000. Add 6000 squared for imbalance. Tester maximizes cost.",
            "At each tooth number predict a cut digit. At T predict a tester digit.",
        )
    )


MARKERS = tuple(f" {i:02d}=" for i in range(N)) + (" T=",)


def balance(ids):
    a = np.asarray(ids)
    if (
        a.ndim != 1
        or len(a) != 17619
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a >= 4**16).any()
        or (a[1:] <= a[:-1]).any()
    ):
        raise ValueError("Expected sorted balance exclusions")
    raw = a.astype("<u4").tobytes()
    if hashlib.sha256(raw).hexdigest() != EXCLUSION:
        raise ValueError("Changed drift exclusions")
    return frozenset(map(int, a))
