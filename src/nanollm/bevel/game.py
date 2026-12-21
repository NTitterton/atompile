"""Portable payoff table for the six-installation bearing game. No test labels."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pyarrow.parquet as pq

from atompile import resources
from atompile.fetch import digest
from atompile.snapshot import Snapshot

from . import command, data, service, study

CREDITS = resources.SOURCES.parent / "examples/bevel/credits.parquet"
PIN = "e87947a9613c2d0036abd2f7956dd4ecf88e35493c9e46a687c99587a5ec225f"
SHAPE = (2592, 6, 2)
PAIR = tuple(combinations(range(SHAPE[1]), 2))


def action(index, size):
    if (
        isinstance(index, (bool, np.bool_))
        or not isinstance(index, (int, np.integer))
        or not 0 <= index < size
    ):
        raise ValueError(f"Expected one integer action in 0..{size - 1}")
    return int(index)


def training():
    if digest(CREDITS) != PIN:
        raise ValueError("Changed training table")
    table = pq.ParquetFile(CREDITS).read()
    n = np.arange(np.prod(SHAPE))
    for key, x in (("index", n // 12), ("case", n // 2 % 6), ("direction", 1 - 2 * (n % 2))):
        if not np.array_equal(table[key].to_numpy(), x):
            raise ValueError("Unexpected launch order")
    return tuple(table[key].to_numpy().reshape(SHAPE) for key in ("credit", "passed"))


def recover(db):
    """Read one split only and restore both directions against the bundled receipt."""
    cfg = command.settings()
    table, passed = training()
    seen = np.zeros(SHAPE, bool)
    credits = np.empty(SHAPE, float)
    verdicts = np.empty(SHAPE, bool)
    plans = {
        (j.case, int(j.trial.load < 0), j.indices[0] // 32): j for j in study.jobs(cfg, "training")
    }
    grid = study.designs(cfg)
    cases = study.conditions(cfg, "training")
    for batch in db.batches("bearings", "train", batch_size=512):
        for r in data.decode(batch, "training"):
            trial = r["trial"]
            i = action(r["index"], len(grid))
            j = action(r["case"], len(cases))
            m = (i, j, int(trial["load"] < 0))
            job = plans[j, m[2], i // 32]
            study.row_check(job, i % 32, r, cfg)
            if (
                seen[m]
                or r["credit"] != table[m]
                or bool(passed[m]) != (not r["violations"])
                or service.grade(r, cfg["gates"]) != r
            ):
                raise ValueError("Different or repeated training launch")
            seen[m] = True
            credits[m] = r["credit"]
            verdicts[m] = not r["violations"]
    if not seen.all():
        raise ValueError("Incomplete training snapshot")
    return credits, verdicts


class Payoffs:
    """Methods shared by the simultaneous designer and installation games."""

    rounds = 4096

    def pay(self, designer, tester):
        return float(
            self.game[action(designer, self.game.shape[0]), action(tester, self.game.shape[1])]
        )

    def bounds(self, designer, tester):
        """A strategy is evaluated against its opponent's best pure reply."""

        def distribution(x, n):
            a = np.asarray(x, np.float64)
            if (
                a.shape != (n,)
                or not np.isfinite(a).all()
                or np.min(a) < 0
                or not np.isclose(a.sum(), 1, rtol=0, atol=1.0e-7)
            ):
                raise ValueError("Expected a probability distribution")
            return a / a.sum()

        a = distribution(designer, self.game.shape[0])
        b = distribution(tester, self.game.shape[1])
        lower = float((a @ self.game).min())
        upper = float((self.game @ b).max())
        return dict(lower=lower, upper=upper, gap=upper - lower)

    def self_play(self, *, rounds=None, rate=0.125):
        """Return mean strategies from simultaneous full-information exponential weights."""
        if rounds is None:
            rounds = self.rounds
        if (
            type(rounds) is not int
            or rounds < 1
            or type(rate) not in (int, float)
            or not 0 < rate <= 1
        ):
            raise ValueError("Use positive rounds and a learning rate in (0, 1]")

        def weights(x):
            raw = np.exp(x - x.max())
            return raw / raw.sum()

        x, y = map(np.zeros, self.game.shape)
        avg_x, avg_y = x.copy(), y.copy()
        for _ in range(rounds):
            p, q = weights(x), weights(y)
            avg_x += p
            avg_y += q
            x += rate * (self.game @ q)
            y -= rate * (p @ self.game)
        return avg_x / rounds, avg_y / rounds


class Game(Payoffs):
    """The designer commits to a mounting and the tester names two hard installations."""

    @classmethod
    def open(cls, folder, *, sha256):
        if not sha256:
            raise ValueError("Pin a Bevel manifest")
        return cls(folder=folder, sha256=sha256)

    def __init__(self, *, folder=None, sha256=None):
        if (folder is None) != (sha256 is None) or (folder is not None and not sha256):
            raise ValueError("Provide a folder with its manifest digest")
        cfg = command.settings()
        self._cfg = cfg
        self._grid = study.designs(cfg)
        self.credit, self.passed = (
            training() if folder is None else recover(Snapshot(folder, sha256=sha256))
        )
        self.cases = np.asarray(study.conditions(cfg, "training"), dtype=np.float64)
        self.designs = np.asarray(self._grid, dtype=np.float64)
        # The settings file lists output then input. Present both in physical turns.
        self.designs[:, 3] /= cfg["grid"]["output_denominator"]
        self.designs[:, 4] /= cfg["grid"]["input_count"]
        self.pairs = np.asarray(PAIR, dtype=np.int32)
        w = cfg["play"]["adversary_weight"]
        self.probability = np.full((len(PAIR), SHAPE[1]), (1.0 - w) / SHAPE[1])
        self.probability[np.arange(len(PAIR))[:, None], self.pairs] += w / 2
        self.utility = service.utility(self.credit[:, :, 0], self.credit[:, :, 1])
        self.game = self.utility @ self.probability.T
        for arr in (
            self.credit,
            self.passed,
            self.cases,
            self.designs,
            self.pairs,
            self.probability,
            self.utility,
            self.game,
        ):
            arr.setflags(write=False)

    def design(self, index, *, case=None):
        """Return a nominal build or place it in one of the six training installations."""
        setup = [0.0] * 7 if case is None else self.cases[action(case, SHAPE[1])].tolist()
        return study.candidate(self._cfg, self._grid[action(index, SHAPE[0])], setup)

    def play(self, designer, tester, rng):
        """A single draw reveals one installation, including both directions."""
        i, j = action(designer, SHAPE[0]), action(tester, len(PAIR))
        k = int(rng.choice(SHAPE[1], p=self.probability[j]))
        info = dict(
            case=k,
            pair=PAIR[j],
            forward=float(self.credit[i, k, 0]),
            reverse=float(self.credit[i, k, 1]),
            passed=tuple(bool(x) for x in self.passed[i, k]),
        )
        return float(self.utility[i, k]), info
