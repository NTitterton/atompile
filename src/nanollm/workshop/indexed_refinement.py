"""Run the measured 1.25 fs schedule on an existing grid using the frozen integrator."""

from __future__ import annotations

import numpy as np

from atompile import indexed_motion as score

from . import indexed_candidates as candidates

sim = candidates.sim
INTERVAL = 0.00125


def trace(grid, settings, reverse=False):
    """Evaluate every original opening. Return the normal order even for a reversed check."""
    m, n = sim.check(grid)
    if (m, n, 8) != sim.shape(1, 1) or settings.shape != (5,) or type(reverse) is not bool:
        raise ValueError("Expected a complete field and original launch conditions")
    inc = -1 if reverse else 1
    codes = np.arange(score.N, dtype=np.int32)[::inc].copy()
    out = np.empty((score.N, sim.WIDTH), dtype="<f8")
    if sim.native().im_drive(m, n, grid, len(codes), codes, INTERVAL, settings, out):
        raise ValueError("Invalid interpolated trajectory")
    readings = out[::inc]
    score.validate(readings)
    return readings


def comparison(five, finer, truth, words):
    """Score both discretizations against their own references and the original joint rule."""
    if five.shape != finer.shape or five.shape != (len(words), score.N, sim.WIDTH):
        raise ValueError("Two complete step settings required")
    fine = score.compare(finer, truth, words)
    coarse, refined = score.labels(five), score.labels(finer)
    paired = coarse & refined
    measured = {k: np.asarray(truth[0][k]) for k in score.old.PANELS}
    target = np.logical_and.reduce(list(measured.values()))
    summary = {}
    for motor in score.MOTORS:
        take = [i for i in range(score.N) if motor == "both" or score.start(i)[1] == motor]

        def rate(a, b, group=take):
            return score.confusion(a[:, group], b[:, group])

        summary[motor] = dict(
            combined=rate(target, paired),
            original=rate(target, coarse),
            shorter=rate(target, refined),
            at_five=rate(measured["5fs"], coarse),
            at_finer=rate(measured["1.25fs"], refined),
            disagreement=rate(coarse, refined),
            individual={
                w: score.confusion(target[i, take], paired[i, take]) for i, w in enumerate(words)
            },
        )
    return dict(finer=fine, paired=summary)
