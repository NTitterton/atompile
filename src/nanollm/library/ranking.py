"""Portable scoring of a legal menu using five conditional distributions."""

from __future__ import annotations

import math

import numpy as np

from nanollm import edit_exposure


def distribution(menus, fields, programs):
    """Return unnormalized and normalized log probabilities in library order."""
    if (
        len(menus) != 5
        or len(fields) != 5
        or not programs
        or len(set(tuple(p) for p in programs)) != len(programs)
        or any(len(p) != 5 for p in programs)
    ):
        raise ValueError("Invalid whole-program menu")
    scores = []
    for menu, values in zip(menus, fields, strict=True):
        v = np.asarray(values, dtype=np.float64)
        if (
            not menu
            or list(menu) != sorted(set(menu))
            or v.shape != (len(menu),)
            or not np.isfinite(v).all()
            or (v > 0).any()
            or abs(np.exp(v).sum() - 1) > 1e-5
        ):
            raise ValueError("Missing or invalid field probability")
        scores.append(dict(zip(menu, v.tolist(), strict=True)))
    if any(type(k) is not int or k not in scores[i] for p in programs for i, k in enumerate(p)):
        raise ValueError("Unknown command")
    raw = [math.fsum(s[k] for s, k in zip(scores, p, strict=True)) for p in programs]
    logz = float(np.logaddexp.reduce(raw))
    return [
        dict(library_index=i, program=list(p), log_probability=x, library_log_probability=x - logz)
        for i, (p, x) in enumerate(zip(programs, raw, strict=True))
    ]


def best(rows):
    if not rows:
        raise ValueError("Empty proposal list")
    return max(range(len(rows)), key=lambda i: rows[i]["library_log_probability"])


def decisions(menus, programs, forecasts, fixed, recommended):
    if (
        set(forecasts) != {"restricted", "supervised", "self_play"}
        or recommended not in ("supervised", "self_play")
        or type(fixed) is not int
        or not 0 <= fixed < len(programs)
    ):
        raise ValueError("Unexpected checkpoint or fixed action")
    indices = {k: best(distribution(menus, v, programs)) for k, v in forecasts.items()}
    indices.update(recommended=indices[recommended], fixed=fixed, center=0)
    controls = edit_exposure.choices(menus, forecasts["restricted"], "library")
    options = list(programs)
    for k in ("original", "adjusted"):
        if controls[k] not in options:
            options.append(controls[k])
        indices[k] = options.index(controls[k])
    return dict(programs=options, actions=indices)
