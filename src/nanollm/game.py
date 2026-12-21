"""A simultaneous one-turn, two-player, zero-sum bearing design game."""

from dataclasses import dataclass
from math import isfinite, log, log1p

from .catalog import choices
from .geometry import Bearing, Tube
from .mechanics import Metrics

GOALS = {"smooth": 0.25, "light": 2.0}
LOADS = (1.0, 2.0, 4.0, 6.0, 8.0)


@dataclass(frozen=True)
class Brief:
    shaft: Tube
    load_nn: float
    goal: str

    def __post_init__(self):
        if not isfinite(self.load_nn) or self.load_nn <= 0 or self.goal not in GOALS:
            raise ValueError("Expected a positive finite load in nN and goal smooth or light")


@dataclass(frozen=True)
class Outcome:
    feasible: bool
    cost: float
    value: float


def score(brief: Brief, action: Bearing, result: Metrics) -> Outcome:
    if brief.shaft != action.shaft:
        raise ValueError("Wrong shaft")
    cost = log1p(result.peak_torque_pn_nm / 0.25) + GOALS[brief.goal] * log(
        action.sleeve.size / 100.0
    )
    feasible = result.retained and result.support_nn >= brief.load_nn
    # Positive is feasible. Within either class the scalar orders designs for a duel.
    if feasible:
        value = 1 / (1 + cost)
    elif result.retained:
        value = min(0.0, result.support_nn / brief.load_nn - 1.0)
    else:
        value = -2.0
    return Outcome(feasible, cost, value)


def duel(a: Outcome, b: Outcome) -> tuple[int, int]:
    win = int(a.value > b.value) - int(a.value < b.value)
    return win, -win


class BearingDuel:
    """Both players see the same legal moves and brief. Only the referee sees labels."""

    def __init__(self, results: dict[Bearing, Metrics]):
        self._results = results
        self._active = False

    def reset(self, brief: Brief) -> tuple[Bearing, ...]:
        moves = tuple(choices(brief.shaft))
        if not moves or not all(move in self._results for move in moves):
            raise ValueError("Need all actions measured for this shaft")
        self._active = True
        self._brief = brief
        self._moves = moves
        return moves

    def step(self, first: Bearing, second: Bearing):
        if not self._active:
            raise RuntimeError("Call reset before each duel")
        if first not in self._moves or second not in self._moves:
            raise ValueError("Illegal design")
        self._active = False
        a = score(self._brief, first, self._results[first])
        b = score(self._brief, second, self._results[second])
        return duel(a, b), (a, b)
