"""Rescore one-tooth repairs, including missed poses and hindsight opportunities."""

from __future__ import annotations

from collections import Counter

import numpy as np

from . import one_tooth_actions as act

g, q, c = act.g, act.q, act.g.c
N = act.N
SCALE = 2 * c.DENOM
METHODS = (*act.ENTRIES, "best")
ROLES = act.a.ARMS[:3]
SEEDS = act.a.game.SEEDS
GROUPS = {
    f"{mode}/{role}": [f"{mode}/{act.a.label(s, role)}" for s in SEEDS]
    for mode in g.MODES
    for role in ROLES
}


def measured(tables, site, probes, blocked, reverse=False):
    if len(probes) != q.BANDS or len(tables) != 2:
        raise ValueError("Missing bands or phases")
    q.game.integer(site, len(q.LOCATIONS))
    ordered = tables[::-1] if reverse else tables
    windows = [c.windows(panel.sums()) for panel in ordered]
    rows = []
    for j in range(q.BANDS)[:: (-1 if reverse else 1)]:
        p = probes[j]
        _, costs, illegal, missed, clipped = g.response(p, blocked, ordered, j, windows)
        # Compare selected words with the original single-word lookup as well.
        seq = g.drawings(p)
        for idx in {0, int(costs.max(1).argmin()), 1 + site % 48}:
            word = q.encode(seq[idx])
            direct = np.stack([t.at(word) for t in ordered], 1).reshape(512, -1)[
                :, 2 * j : 2 * j + 8
            ]
            detail = c.per_load(direct, bool(illegal[idx]))
            if any(
                detail[k] != v[idx].tolist()
                for k, v in [("cost", costs), ("missed", missed), ("clipped", clipped)]
            ):
                raise ValueError("Different score from the original signed rotation")
        rows.append(
            dict(
                id=site * q.BANDS + j,
                costs=costs.tolist(),
                missed=missed.tolist(),
                clipped=clipped.tolist(),
                illegal=illegal.tolist(),
            )
        )
    return rows


def integers(row, k):
    y = np.asarray(row[k], dtype=object)
    if y.shape != (49, 8) or any(type(v) is not int for v in y.ravel()):
        raise ValueError("Expected an integer response for each repair and load")
    return y.astype(np.int64)


def checked(row, index, probe, blocked):
    if (
        set(row) != {"id", "costs", "missed", "clipped", "illegal"}
        or type(row["id"]) is not int
        or row["id"] != index
        or probe.phases != 2
        or type(row["illegal"]) is not list
        or any(type(x) is not bool for x in row["illegal"])
    ):
        raise ValueError("Incorrect response or request order")
    est, banned = g.guess(probe, blocked)
    if banned.tolist() != row["illegal"]:
        raise ValueError("Different imbalance")
    y = integers(row, "costs")
    m = integers(row, "missed")
    z = integers(row, "clipped")
    if np.any(m < 0) or np.any(z < 0) or np.any(m > 512) or np.any(z > 512) or np.any(m + z > 512):
        raise ValueError("Impossible number of failed or clipped poses")
    low = probe.fine * banned[:, None] + m * c.MISS**2 + z * c.CLIP**2
    if np.any(y < low) or np.any(y > low + (512 - m - z) * c.CLIP**2):
        raise ValueError("Cost outside signed response range")
    seen = act.overlap(probe, g.drawings(probe))
    if not np.array_equal(y[seen], est[seen]):
        raise ValueError("A previously measured drawing changed its cost")
    return y, m, z, banned


def vector(actions, n):
    if type(actions) is not list or len(actions) != N:
        raise ValueError("Missing decisions")
    for k in actions:
        q.game.integer(k, n)
    return np.array(actions, dtype=np.int64)


def table(rows, probes, blocked):
    if len(rows) != N or len(probes) != N:
        raise ValueError("Incomplete question set")
    checked_rows = [checked(row, i, probes[i], blocked) for i, row in enumerate(rows)]
    return tuple(np.stack(x) for x in zip(*checked_rows, strict=True))


def compare(matrix, left, right):
    # Every value is a difference for the same request before any averaging.
    def costs(label):
        if label in matrix:
            return matrix[label][None, :]
        return np.stack([matrix[k] for k in GROUPS[label]])

    raw = costs(left) - costs(right)
    if raw.shape[1] != N:
        raise ValueError("Missing pairs")
    per_question = raw.sum(0)
    # No individual difference exceeds 2*512*MISS^2. Accumulate across
    # questions in floating point to avoid overflow for large panels.
    means = raw.mean(0) / SCALE
    return dict(
        left=left,
        right=right,
        mean=float(means.mean()),
        by_seed=(raw.mean(1) / SCALE).tolist(),
        by_offset=means.reshape(len(q.OFFSETS), -1).mean(1).tolist(),
        by_register=means.reshape(len(q.OFFSETS), 8, q.BANDS).mean((0, 2)).tolist(),
        better=int((per_question < 0).sum()),
        equal=int((per_question == 0).sum()),
        worse=int((per_question > 0).sum()),
    )


def grade(rows, probes, blocked, picks, probs):
    if (
        set(picks["actions"]) != set(act.ENTRIES)
        or set(picks["designs"]) != set(act.ENTRIES)
        or set(picks["testers"]) != set(act.TESTERS)
        or set(probs) != set(act.TESTERS)
    ):
        raise ValueError("Missing players")
    costs, missed, clipped, illegal = table(rows, probes, blocked)
    actions = {k: vector(picks["actions"][k], 49) for k in act.ENTRIES}
    actions["best"] = g.candidates(costs, 2)
    options = np.stack([g.drawings(p) for p in probes])
    vis = np.stack([act.overlap(p, s) for p, s in zip(probes, options, strict=True)])
    if vis.sum(1).tolist() != picks["overlap"]:
        raise ValueError("Observation overlap changed")
    idx = np.arange(N)
    keep = costs[:, 0].max(1)
    score = {k: costs[idx, v].max(1) for k, v in actions.items()}
    if np.any(actions["keep"] != 0) or not np.array_equal(
        actions["additive"], [g.guess(p, blocked)[0].max(1).argmin() for p in probes]
    ):
        raise ValueError("Bad control")
    base = score["additive"]
    records = {}
    for name, item in actions.items():
        words = [q.encode(x) for x in options[idx, item]]
        shown = vis[idx, item]
        if name != "best" and (
            words != picks["designs"][name] or int(shown.sum()) != picks["visible"][name]
        ):
            raise ValueError("Submitted drawing changed")
        lost = missed[idx, item]
        cut = clipped[idx, item]
        bad = illegal[idx, item]
        ok = (lost.sum(1) == 0) & ~bad
        values = score[name]
        records[name] = dict(
            **g.summary(item, costs, 2),
            seen=int(shown.sum()),
            unique=len(set(words)),
            missed=int(lost.sum()),
            clipped=int(cut.sum()),
            unbalanced=int(bad.sum()),
            all_loads=int(ok.sum()),
            changed_from_additive=int((item != actions["additive"]).sum()),
            rescued=int(((base > keep) & (values <= keep)).sum()),
            introduced=int(((base <= keep) & (values > keep)).sum()),
            missed_wins=int(((base < keep) & (values >= keep)).sum()),
        )
    testers = {}
    for name in act.TESTERS:
        draw = vector(picks["testers"][name], 8)
        probability = probs[name]
        if (
            probability.shape != (N, 8)
            or not np.isfinite(probability).all()
            or np.any(probability < 0)
            or not np.allclose(probability.sum(1), 1, rtol=0, atol=1e-12)
            or not np.array_equal(probability.argmax(1), draw)
        ):
            raise ValueError("Invalid load probabilities")
        own = name.replace("tester-", "league-")
        cases = costs[idx, actions[own]]
        regret = cases.max(1)[:, None] - cases
        testers[name] = dict(
            opponent=own,
            exact=int((regret[idx, draw] == 0).sum()),
            gap=float(regret[idx, draw].mean() / SCALE),
            mixed_gap=float((probability * regret).sum(1).mean() / SCALE),
            frequency=np.bincount(draw, minlength=8).tolist(),
        )
    primary = compare(score, "guided/league", "additive")
    pairs = [(k, t) for k in GROUPS for t in ("keep", "additive", "best")]
    for mode in g.MODES:
        pairs.extend([(mode + "/league", mode + "/" + key) for key in ROLES[:2]])
    pairs.extend([("guided/" + k, "plain/" + k) for k in ROLES])
    return dict(
        questions=N,
        assessed=N * 49,
        readings=N * 49 * 512 * 8,
        offsets=[list(row) for row in q.OFFSETS],
        overlap={str(k): v for k, v in sorted(Counter(picks["overlap"]).items())},
        primary=primary,
        methods=records,
        testers=testers,
        pairs=[compare(score, x, y) for x, y in pairs],
    )
