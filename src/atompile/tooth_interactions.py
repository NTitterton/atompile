"""Separate interaction within one setting from changing the worst setting.

A row holds one drawing's integer sum of squared torque errors per setting.
Bit j switches the jth selected tooth. Zero is the unchanged production gear.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np


def checked(rows):
    x = np.asarray(rows)
    if (
        x.ndim != 2
        or x.shape[0] not in (2, 4, 8, 16, 32)
        or x.shape[1] < 1
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or int(x.max()) > (2**63 - 1) // 243
    ):
        raise ValueError("Need bounded integer costs for every subset of one to five changes")
    return x.astype(np.int64)


def terms(rows):
    """Möbius inversion anchored at the unchanged gear, in physical bit order."""
    result = checked(rows)
    bit = 1
    while bit < len(result):
        block = result.reshape(-1, 2, bit, result.shape[1])
        block[:, 1] -= block[:, 0]
        bit *= 2
    return result


def combine(delta, order):
    """Retain interactions up to a chosen order, then sum over subsets again."""
    if (
        delta.ndim != 2
        or delta.dtype != np.int64
        or len(delta) not in (2, 4, 8, 16, 32)
        or type(order) is not int
        or not 0 <= order < len(delta).bit_length()
    ):
        raise ValueError("Invalid reconstruction order")
    # At most 3**5 signed input terms in a reconstruction, including intermediate sums.
    result = delta.copy()
    for i in range(len(result)):
        if i.bit_count() > order:
            result[i] = 0
    bit = 1
    while bit < len(result):
        block = result.reshape(-1, 2, bit, result.shape[1])
        block[:, 1] += block[:, 0]
        bit *= 2
    return result


def paths(costs, n):
    """Enumerate every ordering and the smallest possible temporary increase."""
    if len(costs) != 2**n or not 1 <= n <= 5:
        raise ValueError("Need all subset costs")
    trials = []
    for perm in permutations(range(n)):
        route = [0]
        for i in perm:
            route.append(route[-1] | 1 << i)
        changes = [costs[b] - costs[a] for a, b in zip(route[:-1], route[1:], strict=True)]
        trials.append((max(costs[j] for j in route) - costs[0], route, max(changes)))
    gap, best, _ = min(trials)
    # Allow adding a block of teeth in one move. Never undo a change.
    reached = {0: (0, [0])}
    for j in range(1, len(costs)):
        options = [
            (max(width, (j ^ i).bit_count()), [*route, j])
            for i, (width, route) in reached.items()
            if (j & i) == i and costs[j] < costs[i]
        ]
        if options:
            reached[j] = min(options)
    return dict(
        permutations=len(trials),
        monotone=sum(peak <= 0 for _, _, peak in trials),
        strict=sum(peak < 0 for _, _, peak in trials),
        temporary_increase=gap,
        least_peak_path=best,
        strict_blocks=reached.get(len(costs) - 1, (None, []))[0],
        block_path=reached.get(len(costs) - 1, (None, []))[1],
    )


def analyze(rows, words):
    """Compare additive counterfactuals and independently replay all five orders."""
    actual = checked(rows)
    n = len(actual).bit_length() - 1
    if len(words) != len(actual) or len(set(words)) != len(words):
        raise ValueError("Each drawing needs a unique tie-break key")
    changes = terms(actual)
    highest = [int(x) for x in actual.max(1)]
    observed = highest[-1] - highest[0]
    naive = sum(highest[1 << k] - highest[0] for k in range(n))
    approximations = []
    for order in range(1, n + 1):
        estimate = combine(changes, order)
        if order == n and not np.array_equal(estimate, actual):
            raise ValueError("Failed to recover all drawings")
        maximum = estimate.max(1)
        chosen = min(range(len(actual)), key=lambda i: (int(maximum[i]), words[i]))
        err = estimate - actual
        approximations.append(
            dict(
                order=order,
                prediction=int(maximum[-1]) - highest[0],
                greatest_setting_error=int(np.abs(err).max()),
                incorrect_settings=int(np.count_nonzero(err)),
                negative_settings=int(np.count_nonzero(estimate < 0)),
                choice=chosen,
                measured_excess=highest[chosen] - min(highest),
            )
        )
    witness = int(actual[0].argmax())
    fixed_delta = int(actual[-1, witness]) - highest[0]
    fixed_sum = sum(int(actual[1 << k, witness]) - highest[0] for k in range(n))
    additive = approximations[0]["prediction"]
    return dict(
        settings=actual.shape[1],
        drawings=len(words),
        changed_setting=sum(int(i) != witness for i in actual.argmax(1)),
        first_witness=witness,
        last_witness=int(actual[-1].argmax()),
        single_witnesses=[int(actual[1 << i].argmax()) for i in range(n)],
        sum_of_worst_changes=naive,
        sum_before_maximizing=additive,
        measured=observed,
        common_setting=dict(sum_of_changes=fixed_sum, observed=fixed_delta),
        within_setting_gap=observed - additive,
        maximization_gap=additive - naive,
        orders=approximations,
        paths=paths(highest, n),
    )
