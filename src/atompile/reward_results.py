"""Score locked choices from two reward conditions on one unseen, paired panel."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import reward_choices as ballot
from .fetch import digest

d, r = ballot.d, ballot.r
score = r.score
VERSION = "reward-results-1"
REPORT = Path("reports/reward-results.json")
TAPE = d.archive(REPORT)
CREDIT = 2 * score.S * score.N
PRIMARY = "fine_league"
CONTROL = "coarse_league"
OTHERS = tuple(k for k in r.METHODS if k != PRIMARY)
RANKS = (500, 19501)


def observed(pair):
    """Keep the identity and credit of every jointly successful start on both grids."""
    if set(pair) != set(r.STEPS):
        raise ValueError("Expected both grids")
    a, b = (score.Result.unpack(pair[step]) for step in r.STEPS)
    valid = d.s.flags(a.robust & b.robust)
    values = np.where(valid, a.rewards() + b.rewards(), 0)
    if int(values.sum()) != score.dual(a, b)["credit"]:
        raise ValueError("Mismatched robust credits")
    return valid, values


def compare(first, second, equal):
    """Separate work on common starts from changes in pass coverage."""
    a, x = first
    b, y = second
    if (
        any(v.shape != (len(equal), score.N) for v in (a, b, x, y))
        or equal.ndim != 1
        or equal.dtype != bool
        or not len(equal)
        or any(v.dtype != bool for v in (a, b))
        or any(v.dtype != np.int64 for v in (x, y))
        or any(np.any((val < 0) | (val > 2 * score.S * flag)) for flag, val in (first, second))
        or np.any(a[equal] != b[equal])
        or np.any(x[equal] != y[equal])
    ):
        raise ValueError("Incomplete or conflicting credit records")
    shared = a & b
    gain = a & ~b
    loss = b & ~a
    gap = (x - y).sum(axis=1)
    common = int((x[shared] - y[shared]).sum())
    extra = int(x[gain].sum())
    missed = int(y[loss].sum())
    total = int(gap.sum())
    if common + extra - missed != total:
        raise ValueError("Invalid paired decomposition")
    return dict(
        identical=int(equal.sum()),
        win=int((gap > 0).sum()),
        tie=int((gap == 0).sum()),
        loss=int((gap < 0).sum()),
        shared=int(shared.sum()),
        gained=int(gain.sum()),
        lost=int(loss.sum()),
        neither=int((~(a | b)).sum()),
        shared_change=common,
        gain_credit=extra,
        loss_credit=missed,
        change=total,
        mean=total / (len(equal) * CREDIT),
    ), gap


def sensitivity(drafts, gaps):
    """Draw questions within each tooth pair. Take one-based order statistics."""
    if (
        len(drafts) != r.M
        or len(set(drafts)) != r.M
        or [d.holes(q) for q in drafts] != [pair for pair in d.PAIRS for _ in range(4)]
    ):
        raise ValueError("Require four distinct questions for each tooth pair in order")
    if set(gaps) != set(OTHERS) or any(
        v.shape != (r.M,) or v.dtype != np.int64 or np.any(v < -CREDIT) or np.any(v > CREDIT)
        for v in gaps.values()
    ):
        raise ValueError("Expected all paired credit differences")
    spec = r.settings()["test"]
    if (
        spec["primary"] != [PRIMARY, CONTROL]
        or spec["draws"] != 20_000
        or spec["secondary"] != [PRIMARY, "fine_fixed"]
    ):
        raise ValueError("Different registered comparisons")
    gen = np.random.default_rng(spec["resample"])
    totals = np.empty((spec["draws"], len(OTHERS)), dtype=np.int64)
    grid = np.stack([gaps[k] for k in OTHERS], axis=1).reshape(120, 4, len(OTHERS))
    pairs = np.arange(120)[None, :, None]
    for start in range(0, len(totals), 160):
        block = totals[start : start + 160]
        positions = gen.integers(0, 4, (len(block), 120, 4), dtype=np.int64)
        block[:] = grid[pairs, positions].sum(axis=(1, 2))
    bands = {}
    divisor = r.M * CREDIT
    for code, samples in zip(OTHERS, totals.T, strict=True):
        sorted_values = np.sort(samples)
        limits = [int(sorted_values[i - 1]) for i in RANKS]
        bands[code] = dict(
            sha256=hashlib.sha256(samples.astype("<i8").tobytes()).hexdigest(),
            below=int((samples < 0).sum()),
            zero=int((samples == 0).sum()),
            above=int((samples > 0).sum()),
            limits=limits,
            interval=[v / divisor for v in limits],
        )
    return dict(
        draws=len(totals), seed=spec["resample"], ranks=list(RANKS), divisor=divisor, bands=bands
    )


def passed(total, lower):
    return total > 0 and lower > 0


def grade(prompts, actions, ledger, rows):
    """Each unique wheel is simulated once per traversal and reused across policies."""
    expected = ballot.measurement(prompts, actions)
    if d.encode(ledger) != d.encode(expected) or set(rows) != set(ledger["words"]):
        raise ValueError("Measurements and locked choices disagree")
    draws = {w: observed(v) for w, v in rows.items()}
    draws.pop(d.REFERENCE)
    policies = {}
    arrays = {}
    for key in r.METHODS:
        codes = actions[key]
        words = [d.complete(q, c) for q, c in zip(prompts, codes, strict=True)]
        flags, credit = tuple(
            np.stack(values) for values in zip(*(draws[w] for w in words), strict=True)
        )
        arrays[key] = (flags, credit)
        amount = int(credit.sum())
        valid = int(flags.sum())
        policies[key] = dict(
            credit=amount,
            mean=amount / (r.M * CREDIT),
            robust=valid,
            coverage=valid / (r.M * score.N),
            by_question=credit.sum(axis=1).tolist(),
            robust_by_question=flags.sum(axis=1).tolist(),
            frequencies={k: codes.count(k) for k in d.ACTIONS},
            distinct=len(set(codes)),
        )
    matches = {}
    gaps = {}
    for key in OTHERS:
        equal = np.asarray(actions[key]) == np.asarray(actions[PRIMARY])
        matches[key], gaps[key] = compare(arrays[PRIMARY], arrays[key], equal)
    checks = sensitivity(prompts, gaps)
    better = passed(matches[CONTROL]["change"], checks["bands"][CONTROL]["limits"][0])
    return dict(
        questions=r.M,
        unique=len(draws),
        control=d.REFERENCE,
        launches=ledger["launches"],
        payload=d.stamp(rows),
        denominator=r.M * CREDIT,
        policies=policies,
        against=matches,
        sensitivity=checks,
        primary=[PRIMARY, CONTROL],
        improved=better,
    )


def rebuild(pin, doc, raw):
    if not d.fingerprint(pin):
        raise ValueError("Missing decision digest")
    questions = r.fresh(doc["job"]["questions"])
    return dict(
        version=VERSION,
        choices=pin,
        protocol=r.PIN,
        scoring=digest(Path(__file__)),
        **grade(questions, doc["choices"], doc["measurement"], raw),
    )


def checked(pin):
    doc = d.read(REPORT, pin)
    data = d.read(TAPE, doc["archive"], r.MAX, packed=True)
    vote = ballot.locked(doc["choices"])
    expected = rebuild(doc["choices"], vote, data)
    if (
        any(d.encode(doc[k]) != d.encode(v) for k, v in expected.items())
        or doc["repeated"] != doc["launches"]
    ):
        raise ValueError("Different scores or traversal count")
    return doc
