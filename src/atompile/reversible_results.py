"""Score reversible teeth across a fixed range of directional load shares."""

from __future__ import annotations

import math

from . import angle_results as check
from . import reversible_teeth as choices

q = choices.q
DELTAS = (0, -50, 50)
LOADS = q.LEVELS[:2]
MODES = ("reference", *choices.MIXES)


def angles(index):
    if type(index) is not int or not 0 <= index < q.SIZE:
        raise ValueError("Unexpected verification angle")
    return (4 * index + 1) / (4 * q.FINE)


def validate(roles):
    if (
        not isinstance(roles, dict)
        or set(roles) != set(MODES)
        or roles["reference"] != choices.REFERENCE
    ):
        raise ValueError("Missing reference or challenger")
    for k, v in roles.items():
        if (q.game.read(v) == 0) != (k == "reference"):
            raise ValueError("Expected distinct challenger")


def shape(readings):
    if (
        set(readings) != {"refined", "residual"}
        or type(readings["residual"]) not in (int, float)
        or not 0 <= readings["residual"] <= 1e-5
    ):
        raise ValueError("Unresolved final torque or unexpected measurements")
    a = check.checked(readings["refined"], q.SIZE, 2)
    return dict(
        positive=check.summary(a[:, 0]), negative=check.summary(a[:, 1]), combined=check.summary(a)
    )


def relative(left, right, ends):
    if left["combined"]["misses"] or right["combined"]["misses"]:
        return dict(status="miss", improved=False)
    a, b = ([row[k]["squared_ticks"] for k in ("positive", "negative")] for row in (left, right))
    if not all(b):
        raise ValueError("Undefined relative error")
    ratios = choices.fractions(a, b, ends)
    worst = max(ratios)
    return dict(
        status="measured",
        improved=worst < 1,
        tied=worst == 1,
        ratios=[[r.numerator, r.denominator] for r in ratios],
        rms_change_percent=[100 * (math.sqrt(float(r)) - 1) for r in ratios],
        worst_rms_change_percent=100 * (math.sqrt(float(worst)) - 1),
    )


def compare(data, roles):
    validate(roles)
    if set(data) != set(roles.values()):
        raise ValueError("Missing complete drawing")
    readings = {word: shape(v) for word, v in sorted(data.items())}
    scores = {}
    for mode in MODES[1:]:
        row = readings[roles[mode]]
        scores[mode] = {
            name: relative(row, readings[roles["reference"]], ends)
            for name, ends in choices.MIXES.items()
        }
    match = relative(
        readings[roles["balanced"]], readings[roles["equal"]], choices.MIXES["balanced"]
    )
    return dict(
        outcomes=readings,
        vs_reference=scores,
        vs_equal=match,
        primary=scores["balanced"]["balanced"],
    )


def grade(data, roles):
    if set(data) != {str(i) for i in DELTAS}:
        raise ValueError("Require exactly three spacings")
    by_spacing = {str(i): compare(data[str(i)], roles) for i in DELTAS}
    measurements = q.SIZE * len(set(roles.values())) * len(DELTAS) * 2
    misses = sum(
        x["combined"]["misses"] for panel in by_spacing.values() for x in panel["outcomes"].values()
    )
    return dict(
        roles=roles,
        readings=measurements,
        misses=misses,
        primary=by_spacing["0"]["primary"],
        spacings=by_spacing,
    )
