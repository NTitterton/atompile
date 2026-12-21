"""A simultaneous choice among five frozen proposals, evaluated on four complete cycles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atompile.snapshot import Snapshot
from atompile.tasks import fingerprint
from nanollm.drive_game import ACTIONS

from . import screen

CASES = ("nominal", "near", "far", "reverse")
RULE = dict(mean=0.75, worst=0.25, continuous=0.5, preference=0.5, margin=0.01)
COUNT = 5


def payoffs(delivery):
    """Return one utility per action and an antisymmetric payoff for each pair of actions."""
    x = np.asarray(delivery, dtype=np.float64)
    if (
        x.shape[-2:] != (COUNT, len(CASES))
        or not np.isfinite(x).all()
        or np.any((x < 0) | (x > 1.01000001))
    ):
        raise ValueError("Expected five sets of four credited delivery fractions")
    low = x.min(axis=-1)
    value = RULE["mean"] * x.mean(axis=-1) + RULE["worst"] * low

    def win(d):
        # Keep nominal one-point ties under floating-point subtraction such as .51 - .50.
        return np.where(np.abs(d) > RULE["margin"] + np.finfo(float).eps, np.sign(d), 0.0)

    differences = x[..., :, None, :] - x[..., None, :, :]
    wins = RULE["mean"] * win(differences).mean(-1) + RULE["worst"] * win(
        low[..., :, None] - low[..., None, :]
    )
    scores = (
        RULE["continuous"] * (value[..., :, None] - value[..., None, :]) + RULE["preference"] * wins
    )
    return value, scores


@dataclass(frozen=True)
class ProposalSet:
    """Safe player input. No long trajectories, outcomes or other privileged columns."""

    id: str
    prompt: str
    codes: tuple[str, ...]
    logp: tuple[float, ...]
    short: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if (
            not self.prompt
            or fingerprint(self.prompt) != self.id
            or len(self.codes) != COUNT
            or len(set(self.codes)) != COUNT
            or not set(self.codes) <= set(ACTIONS)
            or len(self.logp) != COUNT
            or not np.isfinite(self.logp).all()
            or max(self.logp) > 0
            or np.exp(self.logp).sum() > 1.00001
            or np.diff(self.logp).max() > 1e-6
            or np.shape(self.short) != (COUNT, len(screen.COLUMNS))
            or not np.isfinite(self.short).all()
        ):
            raise ValueError("Invalid proposal set")

    @classmethod
    def from_row(cls, row):
        actions = row["proposals"]
        if [a["rank"] for a in actions] != list(range(1, COUNT + 1)):
            raise ValueError("Expected proposal rank order")
        return cls(
            row["id"],
            row["prompt"],
            tuple(a["code"] for a in actions),
            tuple(a["logp"] for a in actions),
            tuple(tuple(screen.vector(a["short"]).tolist()) for a in actions),
        )


def delivery(row):
    """Referee-only view. The grade crosses the table boundary once, when the episode loads."""
    result = []
    for option in row["proposals"]:
        trial = option["trials"]
        if tuple(t["condition"] for t in trial) != CASES or any(
            type(r["admissible"]) is not bool
            or (not r["admissible"] and r["delivery"] != 0)
            or r["admissible"] == bool(r["failed"])
            for r in trial
        ):
            raise ValueError("Missing case, inconsistent failure or credit for a failed design")
        result.append([t["delivery"] for t in trial])
    return result


class Competition:
    """Load directly from a stream of episode rows, keeping credit private from players."""

    @classmethod
    def open(cls, folder, *, sha256):
        snapshot = Snapshot(folder, sha256=sha256)
        return cls(r for b in snapshot.batches("episodes", "train") for r in b.to_pylist())

    def __init__(self, rows):
        options = []
        grades = []
        for r in rows:
            options.append(ProposalSet.from_row(r))
            grades.append(delivery(r))
        if not options or len({r.id for r in options}) != len(options):
            raise ValueError("Empty or duplicate cycle games")
        self.requests = tuple(options)
        self._value, self._reward = payoffs(grades)

    def __len__(self):
        return len(self.requests)

    def match(self, index, left, right):
        for n, size in ((index, len(self)), (left, COUNT), (right, COUNT)):
            if (
                isinstance(n, (bool, np.bool_))
                or not isinstance(n, (int, np.integer))
                or not 0 <= n < size
            ):
                raise ValueError("Invalid request or placement index")
        r = float(self._reward[index, left, right])
        return (r, -r), tuple(float(self._value[index, i]) for i in (left, right))
