"""Separate a designer's measured feedback from its one unmeasured trial."""

from __future__ import annotations

import struct
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import pair_trial as trial

g, c, q = trial.game, trial.c, trial.q
OFFSETS = (
    (30, 120),
    (-40, 90),
    (-30, -120),
    (40, -90),
    (60, 240),
    (-80, 180),
    (-60, -240),
    (80, -180),
)
PHASES = (1, 3)
LOADS = g.levels(716, 18)
BANDS = 15
SITES = len(OFFSETS) * 8
QUESTIONS = BANDS * SITES
JOBS = tuple((site, phase) for site in range(SITES) for phase in PHASES)
HEADER = struct.Struct("<8sBB36h")
LIMIT = HEADER.size + c.ANGLES * (2 + 4 * 256 * len(LOADS))


def location(site):
    offset, register = divmod(g.integer(site, SITES), 8)
    dx, dy = OFFSETS[offset]
    return 81500 + dx, -5750 + dy, register


def angle(phase, j):
    if type(phase) is not int or phase not in PHASES:
        raise ValueError("Choose one of the two assigned phases")
    return (4 * g.integer(j, c.ANGLES) + phase) / 64


@dataclass(frozen=True)
class Request:
    site: int
    band: int

    def __post_init__(self):
        location(self.site)
        g.integer(self.band, BANDS)

    @property
    def span(self):
        return location(self.site)[0]

    @property
    def axial(self):
        return location(self.site)[1]

    @property
    def register(self):
        return self.site % 8

    @property
    def first(self):
        return LOADS[self.band * 2]

    @property
    def loads(self):
        return LOADS[2 * self.band : 2 * self.band + 8]

    @property
    def index(self):
        return self.site * BANDS + self.band

    def distance(self, other):
        # Same distance function as in training. Angular grid is not a distance feature.
        return g.Request.distance(self, other)


REQUESTS = tuple(Request(site, j) for site in range(SITES) for j in range(BANDS))


def incumbent(probe, predicted):
    if predicted.shape != (trial.KNOWN + trial.ACTIONS, 8) or predicted.dtype != np.int64:
        raise ValueError("Need eight predictions for every drawing")
    words = trial.catalog(probe.draft)
    return trial.choose(predicted[: trial.KNOWN], words[: trial.KNOWN])


def cue(costs, denom):
    if (
        costs.shape != (8,)
        or costs.dtype != np.int64
        or (costs < 0).any()
        or type(denom) is not int
        or denom not in (c.DENOM, 2 * c.DENOM)
    ):
        raise ValueError("Expected eight costs on the assigned grid")
    a, b = map(int, np.argsort(-costs, kind="stable")[:2])
    delta = int(costs[a]) - int(costs[b])
    gap = (2 * delta + denom) // (2 * denom)
    return f"Incumbent worst load {a}, next {b}, gap {gap} in squared error."


def render(request, probe, blocked, *, informed):
    """Neither treatment has access to the extra pair measurements."""
    if type(informed) is not bool:
        raise ValueError("The presence of the cue must be explicit")
    guesses, _ = trial.guess(probe, blocked)
    text = trial.prompt(request, probe, guesses)
    if not informed:
        return text
    lines = text.splitlines()
    if len(lines) != 5 or not lines[1].startswith("Loads 0-7"):
        raise ValueError("Different original prompt")
    lines.insert(2, cue(guesses[incumbent(probe, guesses)], probe.denom))
    return "\n".join(lines)


def head(site, phase):
    location(site)
    angle(phase, 0)
    return HEADER.pack(b"LOADS-01", site, phase, *LOADS)


@dataclass(frozen=True)
class Responses:
    """One 256-angle panel carrying its actual site, phase and signed columns."""

    site: int
    phase: int
    sites: tuple
    ticks: np.ndarray

    def __post_init__(self):
        head(self.site, self.phase)
        c.header(self.sites)
        n = sum(4 ** len(i) for i in self.sites)
        if self.ticks.shape != (n, len(LOADS)) or self.ticks.dtype != np.dtype("<i4"):
            raise ValueError("Incorrect angular table")
        c.valid(self.ticks)
        self.ticks.flags.writeable = False

    def pack(self):
        return head(self.site, self.phase) + c.header(self.sites) + self.ticks.tobytes(order="C")

    @classmethod
    def unpack(cls, site, phase, raw):
        off = HEADER.size + 2 * c.ANGLES
        if (
            type(raw) is not bytes
            or not off < len(raw) <= LIMIT
            or not raw.startswith(head(site, phase))
        ):
            raise ValueError("Unmatched load panel")
        masks = np.frombuffer(raw, dtype="<u2", offset=HEADER.size, count=c.ANGLES)
        scopes = tuple(c.block(int(v)) for v in masks)
        ticks = np.frombuffer(raw, dtype="<i4", offset=off).reshape(-1, len(LOADS))
        return cls(site, phase, scopes, ticks)

    def blocks(self):
        pos = 0
        for scope in self.sites:
            length = 4 ** len(scope)
            yield scope, self.ticks[pos : pos + length]
            pos += length

    def sums(self):
        costs = {}
        for scope, ticks in self.blocks():
            values = c.square(ticks)
            if scope in costs:
                costs[scope] += values
            else:
                costs[scope] = values
        return costs

    def info(self):
        values = self.ticks
        missed = values < -c.MAX
        return dict(
            readings=values.size,
            omitted=int(missed.sum()),
            clipped=int(((abs(values.astype(np.int64)) > c.CLIP) & ~missed).sum()),
            scopes={str(k): v for k, v in sorted(Counter(map(len, self.sites)).items())},
        )


def observe(panels, draft):
    """Recover only the draft and 48 single edits from the local measurements."""
    if (
        len(panels) != 2
        or panels[0].site != panels[1].site
        or {p.phase for p in panels} != set(PHASES)
    ):
        raise ValueError("Need both angular phases from the same placement")
    words = q.changes(q.digits(draft))
    total = np.zeros((64, len(LOADS)), dtype=np.int64)
    for panel in panels:
        for scope, rows in panel.blocks():
            index = np.zeros(64, dtype=np.int64)
            for j in scope:
                index = 4 * index + words[:, j]
            total += c.square(rows[index])
    return tuple(
        q.Feedback(draft, 2, total[:, 2 * j : 2 * j + 8].reshape(16, 4, 8).copy())
        for j in range(BANDS)
    )
