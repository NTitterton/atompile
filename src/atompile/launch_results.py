"""What one irreversible proposal and an optional fallback buy on new S8/H16 drawings."""

from __future__ import annotations

import numpy as np

from . import launch_choices as c

g, s = c.game, c.game.screen
COST = 48
SEED = 7135881
DRAWS = 10000
SOURCES = (*c.SINGLE, "best")
GROUPS = {arm: [c.a.label(k, arm) for k in c.SEEDS] for arm in c.ARM}


def compare(before, after):
    """Count changes relative to exactly the same starting conditions."""
    if not all(type(v) is int and 0 <= v <= s.ALL for v in (before, after)):
        raise ValueError("Missing or invalid launch set")
    new = after & ~before
    lost = before & ~after
    change = new.bit_count() - lost.bit_count()
    parts = [(after & t).bit_count() - (before & t).bit_count() for t in s.TYPES]
    if len(parts) != 8 or sum(parts) != change:
        raise ValueError("Inconsistent launch groups")
    return dict(
        initial=before.bit_count(),
        proposal=after.bit_count(),
        change=change,
        gain=max(0, change),
        added=new.bit_count(),
        lost=lost.bit_count(),
        by_type=parts,
    )


def trials(draft, rows, who):
    if len(rows) != g.G or set(who) != set(c.SINGLE):
        raise ValueError("Incomplete single-change trial")
    front = rows[0].passed
    delta = np.array([r.passed.bit_count() - front.bit_count() for r in rows[1:]], dtype=np.int64)
    gain = np.maximum(0, delta)
    if any(type(v) is not int or not 0 <= v < COST for v in who.values()):
        raise ValueError("Illegal proposal")
    chosen = {**who, "best": g.teacher(rows)}
    if int(gain.max()) != gain[chosen["best"]]:
        raise ValueError("Incorrect upper bound")
    variants = g.edits(draft)
    result = {}
    for k, j in chosen.items():
        one = compare(front, rows[1 + j].passed)
        if one["change"] != int(delta[j]):
            raise ValueError("Inconsistent gain")
        result[k] = dict(action=j, word=variants[1 + j], **one)
    return dict(
        draft=draft,
        initial=front.bit_count(),
        methods=result,
        beneficial=int((delta > 0).sum()),
        unchanged=int((delta == 0).sum()),
        uniform_gain_sum=int(gain.sum()),
        uniform_change_sum=int(delta.sum()),
        best_ties=int((delta == delta.max()).sum()),
    )


def totals(rows, keys):
    n = len(rows)
    if not n or not keys:
        raise ValueError("Need at least one proposal")
    data = [(d, d["methods"][key]) for d in rows for key in keys]
    z = [item["change"] for _, item in data]
    gain = sum(max(0, x) for x in z)
    m = n * len(keys)
    best = sum(row["methods"]["best"]["gain"] for row, _ in data)
    chosen = [x for d, x in data if x["gain"] > 0]
    return dict(
        requests=n,
        attempts=m,
        gain=gain,
        mean=gain / m,
        raw=sum(z),
        mean_raw=sum(z) / m,
        better=len(chosen),
        same=z.count(0),
        worse=sum(x < 0 for x in z),
        fraction_of_available=gain / best if best else None,
        best_positive=sum(x["gain"] == d["methods"]["best"]["gain"] > 0 for d, x in data),
        accepted_losses=sum(x["lost"] for x in chosen),
        accepted_new=sum(x["added"] for x in chosen),
        accepted_losses_present=sum(x["lost"] > 0 for x in chosen),
        accepted_by_type=[sum(x["by_type"][i] for x in chosen) for i in range(8)],
        solved=sum(x["initial"] + x["gain"] == 128 for _, x in data),
    )


def summary(rows):
    if not rows:
        raise ValueError("Empty split")
    initial = sum(x["initial"] for x in rows)
    n = len(rows)
    return dict(
        requests=n,
        initial=initial,
        mean_initial=initial / n,
        improvable=sum(x["methods"]["best"]["gain"] > 0 for x in rows),
        best_ties=sum(x["best_ties"] > 1 for x in rows),
        methods={k: totals(rows, [k]) for k in SOURCES},
        seeds={k: totals(rows, group) for k, group in GROUPS.items()},
        uniform=dict(
            choices=n * COST,
            mean=sum(d["uniform_gain_sum"] for d in rows) / (n * COST),
            mean_raw=sum(d["uniform_change_sum"] for d in rows) / (n * COST),
            beneficial=sum(d["beneficial"] for d in rows),
            unchanged=sum(d["unchanged"] for d in rows),
        ),
    )


def paired(rows, keys, other):
    """Resample drawings, retaining every dependent seed and both methods together."""
    if len(rows) < 2 or not keys or not other:
        raise ValueError("Incomplete paired design")
    denom = len(keys) * len(other)

    def value(row):
        left = sum(row["methods"][k]["gain"] for k in keys)
        right = sum(row["methods"][k]["gain"] for k in other)
        return left * len(other) - right * len(keys)

    d = np.asarray([value(row) for row in rows], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    totals = np.concatenate(
        [d[rng.integers(0, len(d), size=(500, len(d)))].sum(1) for _ in range(DRAWS // 500)]
    )
    low, high = np.percentile(totals, [2.5, 97.5], method="inverted_cdf") / (denom * len(d))
    loo = (d.sum() - d) / ((len(d) - 1) * denom)
    return dict(
        sum_units=int(d.sum()),
        denominator=len(d) * denom,
        mean=float(d.mean() / denom),
        positive=bool(d.sum() > 0),
        wins=int((d > 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d < 0).sum()),
        omit_one=[float(loo.min()), float(loo.max())],
        both_percentiles=[float(low), float(high)],
    )


def testers(rows, note, logp, offset):
    """Inspect each simultaneous tester against its own designer's chosen action."""
    stats = {}
    for seed in c.SEEDS:
        method = c.a.label(seed, "league")
        name = c.a.label(seed, "tester")
        indices = np.array(note["picks"]["conditions"][name][offset : offset + len(rows)])
        prob = np.exp(logp[name][offset : offset + len(rows)])
        if (
            prob.shape != (len(rows), 8)
            or not np.array_equal(indices, prob.argmax(1))
            or not np.allclose(prob.sum(1), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("Wrong challenged condition")
        delta = np.array([r["methods"][method]["by_type"] for r in rows], dtype=np.int64)
        gain = np.maximum(0, delta.sum(1, keepdims=True))
        payoff = (2 * gain + np.clip(delta, -gain, gain)) / 8
        minimum = payoff.min(1)
        active = minimum < payoff.max(1)
        obs = payoff[np.arange(len(rows)), indices]
        stats[name] = dict(
            choices=np.bincount(indices, minlength=8).tolist(),
            unequal=int(active.sum()),
            argmin_among_unequal=int((active & (obs == minimum)).sum()),
            chosen=float(obs.mean()),
            worst=float(minimum.mean()),
            uniform=float(payoff.mean()),
            mixed=float((prob * payoff).sum(1).mean()),
        )
    return stats


def evaluate(panel, starting, answers, note, logp):
    if (
        set(starting) != set(range(g.TOTAL))
        or set(answers) != set(range(g.TRAIN, g.TOTAL))
        or note["questions"] != c.N
    ):
        raise ValueError("Wrong request groups")
    words = c.batch(panel)
    cases = []
    before = {
        k: j
        for word, chunk in zip(panel["train"], (starting[k] for k in range(g.TRAIN)), strict=True)
        for k, j in zip(g.edits(word), chunk, strict=True)
    }
    if len(before) != g.TRAIN * g.G:
        raise ValueError("Duplicated training edits")
    seen = {}
    for j, w in enumerate(words):
        i = g.TRAIN + j
        if len(starting[i]) != 1 or len(answers[i]) != COST:
            raise ValueError("Need one observation and 48 new edits")
        rows = [*starting[i], *answers[i]]
        for k, res in zip(g.edits(w), rows, strict=True):
            if k in before or seen.setdefault(k, res) != res:
                raise ValueError("Training overlap or incompatible repeated start")
        submitted = {k: v[j] for k, v in note["picks"]["moves"].items()}
        record = trials(w, rows, submitted)
        if any(record["methods"][k]["word"] != note["picks"]["edited"][k][j] for k in c.SINGLE):
            raise ValueError("Edited drawing differs from commitment")
        cases.append(record)
    held, known = cases[: g.NEW], cases[g.NEW :]
    test, examples = summary(held), summary(known)
    league = GROUPS["league"]
    primary = paired(held, league, ["table"])
    if not np.isclose(
        primary["mean"], test["seeds"]["league"]["mean"] - test["methods"]["table"]["mean"]
    ):
        raise ValueError("Mismatched pairing")
    body = dict(
        primary=primary,
        test=test,
        example=examples,
        opponents=testers(held, note, logp, 0),
        familiar_opponents=testers(known, note, logp, g.NEW),
        paired={
            k: paired(held, league, group)
            for k, group in [
                ("direct", GROUPS["direct"]),
                ("supervised", GROUPS["supervised"]),
                ("base", ["base"]),
            ]
        },
        resampling=dict(seed=SEED, draws=DRAWS, unit="new draft", percentiles=[2.5, 97.5]),
    )
    return body, cases
