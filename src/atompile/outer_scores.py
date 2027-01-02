"""Pool the nine registered decisions on the same joint five-brake starts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import outer_choices as ballot
from . import reward_results as earlier
from .fetch import digest

d, o = ballot.d, ballot.o
r, score = o.reward, o.reward.score
PLAN = Path("reports/outer-trials.json")
REPORT = Path("reports/outer-scores.json")
TAPE = d.archive(REPORT)
CREDIT = earlier.CREDIT
PRIMARY, CONTROL = o.PRIMARY
METHODS = o.POLICIES + o.REFERENCES
OTHERS = tuple(k for k in METHODS if k != PRIMARY)
RANKS = (500, 19501)


def ledger_for(prompts, actions):
    d.names(prompts, "test")
    if set(actions) != set(METHODS) or any(len(v) != r.M for v in actions.values()):
        raise ValueError("Every method must answer each drawing")
    words = [d.REFERENCE]
    counts = []
    for i, q in enumerate(prompts):
        unique = list(dict.fromkeys(d.complete(q, actions[k][i]) for k in METHODS))
        counts.append(len(unique))
        words.extend(unique)
    if len(words) != len(set(words)):
        raise ValueError("Test wheels overlap across drawings")
    return dict(words=words, launches=len(words) * 1280, counts=counts)


def partition(prompts, outer, original):
    """Reuse only identical oriented wheels already selected in Reward Steps."""
    if set(outer) != set(o.POLICIES):
        raise ValueError("Expected both views at all three stages")
    prior = earlier.ballot.measurement(prompts, original)
    actions = outer | {key: original[key] for key in o.REFERENCES}
    ledger = ledger_for(prompts, actions)
    known = set(prior["words"])
    reuse = [w for w in ledger["words"][1:] if w in known]
    # Each new traversal includes an independent reference.
    measure = [d.REFERENCE] + [w for w in ledger["words"][1:] if w not in known]
    if set(reuse) & set(measure) or len(reuse) + len(measure) != len(ledger["words"]):
        raise ValueError("Overlapping trial sources")
    return dict(
        ledger=ledger, choices=actions, measure=measure, reuse=reuse, additional=len(measure) * 1280
    )


def schedule(choices, rewards):
    new = ballot.locked(choices)
    previous = earlier.ballot.locked(rewards)
    if new["questions"] != previous["job"]["questions"]:
        raise ValueError("Different test questions")
    rows = r.fresh(new["questions"])
    if earlier.ballot.measurement(rows, previous["choices"]) != previous["measurement"]:
        raise ValueError("Different original trial inventory")
    return dict(
        version=o.VERSION,
        protocol=o.PIN,
        scoring=digest(Path(__file__)),
        choices=choices,
        rewards=rewards,
        questions=new["questions"],
        **partition(rows, new["choices"], previous["choices"]),
    )


def locked(pin):
    plan = d.read(PLAN, pin)
    if d.encode(plan) != d.encode(schedule(plan["choices"], plan["rewards"])):
        raise ValueError("Changed union of test wheels")
    return plan


def joined(plan, rows, first):
    if (
        set(rows) != set(plan["measure"])
        or set(plan["reuse"]) != set(first).intersection(plan["ledger"]["words"]) - {d.REFERENCE}
        or set(rows) & set(first) != {d.REFERENCE}
        or d.encode(first[d.REFERENCE]) != d.encode(rows[d.REFERENCE])
    ):
        raise ValueError("Inconsistent control, trial counts or wheel identities")
    return {**rows, **{w: first[w] for w in plan["reuse"]}}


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
    spec = o.settings()["test"]
    if (
        spec["primary"] != [PRIMARY, CONTROL]
        or spec["draws"] != 20_000
        or spec["resample"] != o.RESAMPLE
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


def grade(prompts, actions, ledger, rows):
    """Each unique wheel is simulated once per traversal and reused across policies."""
    expected = ledger_for(prompts, actions)
    if d.encode(ledger) != d.encode(expected) or set(rows) != set(ledger["words"]):
        raise ValueError("Measurements and locked choices disagree")
    draws = {w: earlier.observed(v) for w, v in rows.items()}
    draws.pop(d.REFERENCE)
    policies = {}
    arrays = {}
    for key in METHODS:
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
        matches[key], gaps[key] = earlier.compare(arrays[PRIMARY], arrays[key], equal)
    checks = sensitivity(prompts, gaps)
    better = earlier.passed(matches[CONTROL]["change"], checks["bands"][CONTROL]["limits"][0])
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


def rebuild(pin, plan, results, rows):
    reference = earlier.checked(results)
    if reference["choices"] != plan["rewards"]:
        raise ValueError("Unrelated reward comparison")
    old = d.read(earlier.TAPE, reference["archive"], r.MAX, packed=True)
    union = joined(plan, rows, old)
    summary = grade(r.fresh(plan["questions"]), plan["choices"], plan["ledger"], union)
    for key in o.REFERENCES:
        if summary["policies"][key] != reference["policies"][key]:
            raise ValueError("Changed shared method scores")
    return dict(
        version=o.VERSION,
        protocol=o.PIN,
        plan=pin,
        reference=results,
        reused=len(plan["reuse"]),
        additional=plan["additional"],
        scoring=digest(Path(__file__)),
        **summary,
    )


def checked(pin):
    doc = d.read(REPORT, pin)
    rows = d.read(TAPE, doc["archive"], r.MAX, packed=True)
    plan = locked(doc["plan"])
    expected = rebuild(doc["plan"], plan, doc["reference"], rows)
    if (
        any(d.encode(doc[k]) != d.encode(v) for k, v in expected.items())
        or doc["repeated"] != plan["additional"]
    ):
        raise ValueError("Different score or number of new launches")
    return doc
