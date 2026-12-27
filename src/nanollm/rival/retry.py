"""Spend a repeated second proposal on a different, legally reachable mounting.

No simulator scores enter this calculation. The second edit is always relative to the
first proposal, even if the opening performed better.
"""

from __future__ import annotations

import numpy as np

from . import features, program


def toward(current, target, *, fault):
    """Nearest allowed increments, in the grammar's order on exact ties."""
    tokens = features.encoding(current.program, target.program)
    return program.Edit.from_tokens(fault, tokens)


def redirect(opening, current, proposed, target):
    """Keep every novel proposal. Try the supplied target only on a repeated build."""
    prior = (opening, current)
    if proposed.apply(current) not in prior:
        return proposed
    candidate = toward(current, target, fault=proposed.fault)
    return proposed if candidate.apply(current) in prior else candidate


def alternate(opening, current, proposed, probabilities):
    """Change one field using its original prefix, without rescoring the fixed suffix."""
    axes = program.domains()
    p = np.asarray(probabilities, dtype=np.float64)
    size = max(max(axis) for axis in axes) + 1
    if (
        p.shape != (len(axes), size)
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, rtol=1e-6, atol=1e-7)
        or tuple(p.argmax(1)) != proposed.values
        or any(
            row[j] for row, axis in zip(p, axes, strict=True) for j in range(size) if j not in axis
        )
    ):
        raise ValueError("Expected six masked distributions with the given greedy winners")
    prior = (opening, current)
    if proposed.apply(current) not in prior:
        return proposed
    values = proposed.values
    best, ratio = proposed, 0.0
    for i, axis in enumerate(axes[1:], start=1):
        for code in sorted(axis):
            if code == values[i]:
                continue
            relative = p[i, code] / p[i, values[i]]
            if relative <= ratio:
                continue
            changed = program.Edit(*values[:i], code, *values[i + 1 :])
            if changed.apply(current) not in prior:
                best, ratio = changed, relative
    return best
