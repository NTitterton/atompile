"""Optional deployment ranking using the teacher's joint exposure to each edit pair."""

from __future__ import annotations

import heapq
import math

import numpy as np

from .edit_exposure import choices, mixture


def rank(menus, values, budget):
    if type(budget) is not int or not 1 <= budget <= 32:
        raise ValueError("Supply a budget from 1 to 32")
    # Keep the same top-1 rule used for the predeclared exposure analysis.
    main = choices(menus, values, "deployment")["adjusted"]
    prior = mixture(*menus[:2])
    logits = np.add.outer(np.asarray(values[0], float), np.asarray(values[1], float)) - np.log(
        prior
    )
    logz = float(np.logaddexp.reduce(logits.ravel()))
    raw = [dict(zip(menu, score, strict=True)) for menu, score in zip(menus, values, strict=True)]
    candidates = heapq.nsmallest(
        budget,
        (
            (-float(logits[i, j]), (a, b))
            for i, a in enumerate(menus[0])
            for j, b in enumerate(menus[1])
        ),
    )
    for field in raw[2:]:
        candidates = heapq.nsmallest(
            budget,
            (
                (cost - float(lp), (*move, v))
                for cost, move in candidates
                for v, lp in field.items()
            ),
        )
    if list(candidates[0][1]) != main:
        raise ValueError("Top program differs from the paired analysis")
    return [
        dict(
            program=list(move),
            log_probability=float(
                math.fsum(
                    probabilities[code] for probabilities, code in zip(raw, move, strict=True)
                )
            ),
            adjusted_log_probability=-cost - logz,
        )
        for cost, move in candidates
    ]
