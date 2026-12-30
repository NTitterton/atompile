"""Which designer gains from identifying the two hardest known loads?"""

from __future__ import annotations

import numpy as np

from . import feedback_moves as m
from . import pair_results as old

g, api, N = m.g, m.api, m.N
COST = old.SCALE
GROUPS = {
    "/".join((w, p, role)): [m.key(w, p, m.a.label(seed, role)) for seed in g.game.SEEDS]
    for w, p in m.CROSSES
    for role in m.a.ARMS[:3]
}
MAIN = "informed/informed/league"
CONTROL = "plain/plain/league"
METHODS = (*m.METHODS, "oracle")


def mapping(weights, prompt):
    """Present one crossing to the published Pair Trial checker."""
    names = {k: k for k in g.BASELINES}
    names.update(raw="raw/" + prompt, base="additive")
    names.update({name: m.key(weights, prompt, name) for name in m.a.DESIGNERS if name != "base"})
    return names


def subset(picks, i, names):
    return dict(
        incumbent=[picks["incumbent"][i]],
        **{
            k: {label: [picks[k][name][i]] for label, name in names.items()}
            for k in ("actions", "words")
        },
    )


def measure(i, probe, results, picks):
    """Store the union of distinct proposals. Count the neighborhood just once."""
    g.game.integer(i, N)
    shared = None
    union = {}
    for w, p in m.CROSSES:
        row = old.measure(0, probe, results, subset(picks, i, mapping(w, p)))
        for item in row.pop("records"):
            if union.setdefault(item["index"], item) != item:
                raise ValueError("Same drawing has different costs")
        if shared is not None and shared != row:
            raise ValueError("Different neighborhood or incumbent")
        shared = row
    return dict(shared, id=i, records=[union[j] for j in sorted(union)])


def checked(row, probe, blocked, picks):
    i = g.game.integer(row["id"], N)
    records = row["records"]
    indices = [v["index"] for v in records]
    if any(type(j) is not int for j in indices) or indices != sorted(set(indices)):
        raise ValueError("Duplicated or unordered drawing")
    seen = row["incumbent"]
    pos = g.KNOWN + g.order(probe)[1]
    oracle = int(pos[g.game.integer(row["oracle"], g.ACTIONS)])
    used = set()
    outcome, illegal = {}, {}
    for w, p in m.CROSSES:
        names = mapping(w, p)
        public = subset(picks, i, names)
        keys = {
            seen,
            oracle,
            *(int(pos[g.game.integer(x[0], g.ACTIONS)]) for x in public["actions"].values()),
        }
        used.update(keys)
        part = dict(row, id=0, records=[v for v in records if v["index"] in keys])
        values, bad = old.checked(part, probe, blocked, public)
        for label, v in values.items():
            key = names.get(label, label)
            if key in outcome and (
                not np.array_equal(outcome[key], v) or illegal[key] != bad[label]
            ):
                raise ValueError("Unmatched shared outcome")
            outcome[key], illegal[key] = v, bad[label]
    if (
        used != set(indices)
        or set(outcome) != {"incumbent", *METHODS}
        or any(sum(sum(r[k]) for r in records) > row[k] for k in ("missed", "clipped"))
    ):
        raise ValueError("Unexpected drawings or affected-angle counts")
    return outcome, illegal


def compare(peaks, left, right):
    """Orient the cost differences left minus right, negative is favorable."""

    def stack(group):
        return np.stack([peaks[k] for k in GROUPS.get(group, [group])])

    diff = stack(left) - stack(right)
    if (
        diff.ndim != 2
        or diff.shape[1] != N
        or diff.shape[0] not in (1, 3)
        or diff.dtype != np.int64
    ):
        raise ValueError("Incorrect comparison panel")
    individual = diff.sum(0)
    grid = diff.mean(0).reshape(2, 4, 8, api.BANDS) / COST
    by_site = grid.mean(-1)
    offsets = by_site.mean(-1)
    omit = [float(np.delete(offsets, j, axis=1).mean()) for j in range(4)]
    return dict(
        left=left,
        right=right,
        mean=float(offsets.mean()),
        seed=(diff.mean(1) / COST).tolist(),
        better=int((individual < 0).sum()),
        tied=int((individual == 0).sum()),
        worse=int((individual > 0).sum()),
        radius=offsets.mean(1).tolist(),
        direction=offsets.mean(0).tolist(),
        omitted=omit,
        range=[min(omit), max(omit)],
        offsets=offsets.ravel().tolist(),
        installations=by_site.ravel().tolist(),
        registers=by_site.mean((0, 1)).tolist(),
        bands=grid.mean((0, 1, 2)).tolist(),
    )


def diagnostics(base, trial, additive, attacks):
    """Score a tester on fixed proposals and on its own designer's kept trials."""
    n = len(base)
    if (
        base.shape != (n, 8)
        or not n
        or trial.shape != base.shape
        or additive.shape != base.shape
        or any(v.dtype != np.int64 or np.any(v < 0) for v in (base, trial, additive))
        or attacks.shape != base.shape
        or not np.isfinite(attacks).all()
        or (attacks < 0).any()
        or not np.allclose(attacks.sum(1), 1, atol=1e-9, rtol=0)
    ):
        raise ValueError("Invalid tester cases")
    row = np.arange(n)
    worst = trial.max(1)
    gain = np.maximum(0, base.max(1) - worst)
    active = gain > 0
    equal = trial == worst[:, None]
    fixed = additive == additive.max(1, keepdims=True)
    prior = base.argmax(1)
    hard = attacks.argmax(1)
    # Training reward is gain / 150 plus an optional bonus at most half that.
    extra = np.minimum(gain[:, None], worst[:, None] - trial) / (2 * COST * g.SCALE)
    return dict(
        fixed=int(fixed[row, hard].sum()),
        fixed_incumbent=int(fixed[row, prior].sum()),
        fixed_seven=int(fixed[:, 7].sum()),
        fixed_ties=int((fixed.sum(1) > 1).sum()),
        fixed_expected=float((fixed * attacks).sum()),
        fixed_uniform=float(fixed.sum() / 8),
        accepted=int(active.sum()),
        hard=int((equal[row, hard] & active).sum()),
        incumbent=int((equal[row, prior] & active).sum()),
        seven=int((equal[:, 7] & active).sum()),
        expected=float((equal * attacks)[active].sum()),
        uniform=float(equal[active].sum() / 8),
        choices=np.bincount(hard, minlength=8).tolist(),
        bonus_hard=float(extra[row, hard].mean()),
        bonus_soft=float((extra * attacks).sum(1).mean()),
        bonus_incumbent=float(extra[row, prior].mean()),
        bonus_seven=float(extra[:, 7].mean()),
        bonus_uniform=float(extra.mean()),
        base_reward=float(gain.mean() / (COST * g.SCALE)),
    )


def grade(rows, probes, blocked, picks, probs):
    if (
        [x["id"] for x in rows] != list(range(N))
        or len(probes) != N
        or set(probs) != set(m.TESTERS)
        or set(picks["actions"]) != set(m.METHODS)
    ):
        raise ValueError("Incomplete evaluation grid")
    exact = m.validated(picks)
    items = [checked(row, probe, blocked, picks) for row, probe in zip(rows, probes, strict=True)]
    data = {k: np.stack([v[k] for v, _ in items]) for k in ("incumbent", *METHODS)}
    base = data["incumbent"][:, 0].max(1)
    possible = np.maximum(0, base - data["oracle"][:, 0].max(1))
    peaks = {"incumbent": base}
    methods = {}
    for k in METHODS:
        raw = data[k]
        trial = raw[:, 0].max(1)
        accepted = trial < base
        final = np.where(accepted[:, None, None], raw, data["incumbent"])
        bad = np.array([invalid[k] for _, invalid in items])
        peaks[k] = final[:, 0].max(1)
        gain = base - peaks[k]
        if (gain > possible).any() or (gain < 0).any():
            raise ValueError("Outside known bounds")
        methods[k] = dict(
            peak=float(peaks[k].mean() / COST),
            trial=float(trial.mean() / COST),
            mean=float(final[:, 0].mean() / COST),
            gain=float(gain.mean() / COST),
            fraction=float(gain.mean() / possible.mean()) if possible.any() else None,
            adopted=int(accepted.sum()),
            harm_if_forced=int((trial > base).sum()),
            max_gain=int(((possible > 0) & (gain == possible)).sum()),
            no_gain_when_possible=int(((possible > 0) & ~accepted).sum()),
            unbalanced=int(bad.sum()),
            accepted_unbalanced=int((bad & accepted).sum()),
            missed=int(raw[:, 1].sum()),
            clipped=int(raw[:, 2].sum()),
            final_missed=int(final[:, 1].sum()),
            final_clipped=int(final[:, 2].sum()),
        )
        if k != "oracle":
            methods[k].update(
                distinct=len(set(picks["words"][k])),
                changed_from_additive=sum(
                    x != y
                    for x, y in zip(picks["actions"][k], picks["actions"]["additive"], strict=True)
                ),
            )
    testers = {}
    for k in m.TESTERS:
        if not np.allclose(probs[k], exact[k], rtol=0, atol=1e-12):
            raise ValueError("Incorrect tester probabilities")
        testers[k] = diagnostics(
            data["incumbent"][:, 0],
            data[k.replace("tester", "league")][:, 0],
            data["additive"][:, 0],
            exact[k],
        )
    references = ["incumbent", *g.BASELINES, *m.RAW, "oracle", *(k for k in GROUPS if k != MAIN)]
    return dict(
        questions=N,
        drawings=N * (g.KNOWN + g.ACTIONS),
        readings=N * (g.KNOWN + g.ACTIONS) * 512 * 8,
        incumbent=float(base.mean() / COST),
        possible=int((possible > 0).sum()),
        **{
            key: sum(row[key] for row in rows)
            for key in ("helpful", "missed", "clipped", "illegal")
        },
        methods=methods,
        testers=testers,
        primary=compare(peaks, MAIN, CONTROL),
        paired={ref: compare(peaks, MAIN, ref) for ref in references},
        prompt_effect={
            w: compare(peaks, w + "/informed/league", w + "/plain/league") for w in m.VIEWS
        },
        training_effect={
            p: compare(peaks, "informed/" + p + "/league", "plain/" + p + "/league")
            for p in m.VIEWS
        },
    )
