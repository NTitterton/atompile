"""Separate prompt format, aggregation and historical judgment in Inspect Design."""

from __future__ import annotations

from statistics import median

import numpy as np

from . import direct_grades as grades
from . import inspection_choices as c

a, p = c.a, c.p
D = c.D
N = p.EVAL
PHASES = p.PHASES
FORMATS = ("public", "inspection")
POLICIES = ("vote", "mean", "difference", "bounded", "combined")
SPLIT = "inspect_design"


def policies(raw, base, prior):
    """Three seeds, one batch. The original two rules are the first and last."""
    if (
        base.ndim != 2
        or base.shape[1] != D
        or raw.shape != (3, *base.shape)
        or prior.shape != base.shape
        or prior.dtype != np.int64
        or raw.dtype != np.float32
        or base.dtype != np.float32
        or not 0 < len(base) <= p.WIDTH
        or not np.isfinite(raw).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("Need three comparable seeds, frozen scores and the original history")
    scored = [a.policy(seed, base, prior) for seed in raw]
    delta = np.stack([item.correction for item in scored])
    scores = {
        "vote": grades.d.ensemble(SPLIT, raw.argmax(axis=2)),
        "mean": raw.mean(axis=0, dtype=np.float64).argmax(1),
        "difference": (raw - base).mean(axis=0, dtype=np.float64).argmax(1),
        "bounded": a.softmax(delta)[0].mean(axis=0).argmax(1),
        "combined": np.stack([item.log for item in scored]).mean(axis=0).argmax(1),
    }
    return {k: v.astype(np.uint8) for k, v in scores.items()}, delta.mean(axis=0)


def align(data, outcomes, words, seen):
    """Check that both input formats have the same drawings in the same order."""
    if seen.shape != (len(words), c.T) or seen.dtype != np.uint8 or np.any(seen > 2):
        raise ValueError("Invalid initial grades")
    table = []
    for i, (word, row, (old, strong, after)) in enumerate(zip(words, data, outcomes, strict=True)):
        if (
            word != row[0]
            or old != int.from_bytes(np.packbits(seen[i] > 0, bitorder="little"), "little")
            or strong != int.from_bytes(np.packbits(seen[i] == 2, bitorder="little"), "little")
            or len(after) != D
            or any(not 0 <= v < 1 << c.T for v in after)
        ):
            raise ValueError("Mismatched drawing, opening, or outcome")
        table.append((old, after))
    return table


def outcomes(panel):
    """Return a win mask and the recovered and lost start counts for all moves."""
    new = np.array(
        [[(v & ~old).bit_count() for v in after] for old, after in panel], dtype=np.uint8
    )
    lost = np.array(
        [[(old & ~v).bit_count() for v in after] for old, after in panel], dtype=np.uint8
    )
    return (new > 0) & (lost == 0), new, lost


def score(truth, action, historical):
    wins, gains, losses = truth
    idx = np.arange(len(wins))
    if any(x.shape != wins.shape or x.ndim != 2 or x.shape[1] != D for x in truth) or any(
        y.shape != idx.shape or y.dtype != np.uint8 or np.any(y >= D) for y in (action, historical)
    ):
        raise ValueError("Invalid decisions or grade matrix")
    use = wins[idx, action]
    reference = wins[idx, historical]
    gain = gains[idx, action]
    lose = losses[idx, action]
    return dict(
        strict=int(use.sum()),
        damaged=int((lose > 0).sum()),
        restored=int(gain.sum()),
        lost=int(lose.sum()),
        net=int(gain.sum()) - int(lose.sum()),
        edits=grades.frequency(action.tolist()),
        changed=int((action != historical).sum()),
        won_only=int((use & ~reference).sum()),
        history_only=int((reference & ~use).sum()),
        common=int((reference & use).sum()),
    )


def offsets(prior, adjustment, wins, combined, backwards=False):
    """Evaluate the same averaged adjustment on every circular reassignment."""
    size = len(prior)
    shape = (size, D)
    if (
        size < 2
        or prior.shape != shape
        or prior.dtype != np.int64
        or wins.shape != shape
        or wins.dtype != bool
        or adjustment.shape != shape
        or adjustment.dtype != np.float64
        or not np.isfinite(adjustment).all()
        or np.any(np.abs(adjustment) > 1)
        or combined.shape != (size,)
        or combined.dtype != np.uint8
    ):
        raise ValueError("Invalid offset comparison")
    idx = np.arange(size)
    fixed = 2.0 * prior / p.r.SCALE
    extended = np.concatenate([adjustment, adjustment[:-1]])
    values = [0] * size
    for k in reversed(range(size)) if backwards else range(size):
        choice = np.argmax(fixed + extended[k : k + size], axis=1)
        if k == 0 and not np.array_equal(choice, combined):
            raise ValueError("Offset zero did not reproduce the original decisions")
        values[k] = int(wins[idx, choice].sum())
    return values


def summarize(values):
    if len(values) < 2 or any(type(v) is not int or v < 0 or v > len(values) for v in values):
        raise ValueError("Need one win count per circular assignment")
    present, *wrong = values
    ranked = sorted(wrong)
    return dict(
        unshifted=present,
        minimum=ranked[0],
        median=median(ranked),
        maximum=ranked[-1],
        fewer=sum(v < present for v in wrong),
        equal=wrong.count(present),
        more=sum(v > present for v in wrong),
    )
