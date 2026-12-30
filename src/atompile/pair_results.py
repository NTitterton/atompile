"""Pair Trial outcomes. Distinguish the trial, the accepted gear and the oracle."""

from __future__ import annotations

import hashlib

import numpy as np

from . import pair_moves as m

a, g, N = m.a, m.g, m.N
q = g.q
K = g.KNOWN
SCALE = 2 * g.c.DENOM
METHODS = (*m.METHODS, "oracle")
GROUPS = {role: [a.label(s, role) for s in g.game.SEEDS] for role in a.ARMS[:3]}


def stamp(rows):
    return hashlib.sha256(np.ascontiguousarray(rows, dtype="<i8").tobytes()).hexdigest()


def measure(i, p, results, picks):
    """Keep every proposed drawing and the oracle. Commit the full neighborhood."""
    actual, bad, missed, clipped = results
    if (
        actual.shape != (K + g.ACTIONS, 8)
        or actual.dtype != np.int64
        or p.phases != 2
        or bad.shape != (len(actual),)
        or bad.dtype != np.bool_
        or missed.shape != actual.shape
        or clipped.shape != actual.shape
        or not np.all((actual >= 0) & (actual <= p.fine * 2))
    ):
        raise ValueError("Incomplete test neighborhood")
    seq = g.catalog(p.draft)
    seen = g.choose(actual[:K], seq[:K])
    if seen != picks["incumbent"][i]:
        raise ValueError("Different incumbent")
    idx = K + g.order(p)[1]
    best = g.choose(actual[idx], seq[idx])
    choices = {k: g.game.integer(picks["actions"][k][i], g.ACTIONS) for k in m.METHODS}
    choices["oracle"] = best
    used = sorted({seen, *(int(idx[x]) for x in choices.values())})
    records = []
    for j in used:
        records.append(
            dict(
                index=j,
                drawing=q.encode(seq[j]),
                cost=actual[j].tolist(),
                illegal=bool(bad[j]),
                missed=missed[j].tolist(),
                clipped=clipped[j].tolist(),
            )
        )
    rows = np.column_stack((actual, bad, missed, clipped))
    peaks = actual[idx].max(1)
    return dict(
        id=i,
        incumbent=seen,
        oracle=best,
        records=records,
        sha256=stamp(rows),
        helpful=int((peaks < actual[seen].max()).sum()),
        count=len(actual),
        illegal=int(bad.sum()),
        missed=int(missed.sum()),
        clipped=int(clipped.sum()),
    )


def checked(row, p, blocked, picks):
    """Check the stored incumbent, every action mapping and outcome ranges."""
    i = g.game.integer(row["id"], N)
    words = g.catalog(p.draft)
    estimate, bad = g.guess(p, blocked)
    seen = g.choose(estimate[:K], words[:K])
    if (
        p.phases != 2
        or seen != row["incumbent"]
        or seen != picks["incumbent"][i]
        or row["count"] != len(words)
        or row["illegal"] != int(bad.sum())
        or len(bytes.fromhex(row["sha256"])) != 32
    ):
        raise ValueError("Changed request or balance")
    g.game.integer(row["helpful"], g.ACTIONS + 1)
    order = K + g.order(p)[1]
    indices = {"incumbent": seen}
    for name in METHODS:
        action = row["oracle"] if name == "oracle" else picks["actions"][name][i]
        j = int(order[g.game.integer(action, g.ACTIONS)])
        if name != "oracle" and picks["words"][name][i] != q.encode(words[j]):
            raise ValueError("Different submitted gear")
        indices[name] = j
    keys = sorted(set(indices.values()))
    if [s["index"] for s in row["records"]] != keys:
        raise ValueError("Missing or duplicated trial")
    missed = g.game.integer(row["missed"], len(words) * 8 * 512 + 1)
    clipped = g.game.integer(row["clipped"], len(words) * 8 * 512 + 1)
    if missed + clipped > len(words) * 8 * 512:
        raise ValueError("Impossible count of affected angles")
    records = {}
    for s in row["records"]:
        j = s["index"]
        if s["drawing"] != q.encode(words[j]) or s["illegal"] is not bool(bad[j]):
            raise ValueError("Wrong physical cut or balance")
        data = np.asarray([s[k] for k in ("cost", "missed", "clipped")])
        if data.shape != (3, 8) or data.dtype.kind != "i" or (data < 0).any():
            raise ValueError("Incomplete cost record")
        v, x, y = data
        uncharged = v - int(bad[j]) * p.fine
        if (
            np.any(x > 512)
            or np.any(y > 512)
            or np.any(x + y > 512)
            or np.any(uncharged < x * g.c.MISS**2 + y * g.c.CLIP**2)
            or np.any(uncharged > x * g.c.MISS**2 + (512 - x) * g.c.CLIP**2)
            or (j == seen and not np.array_equal(v, estimate[seen]))
        ):
            raise ValueError("Invalid angular cost")
        records[j] = data
    if (
        sum(v[1].sum() for v in records.values()) > missed
        or sum(v[2].sum() for v in records.values()) > clipped
    ):
        raise ValueError("Incompatible angle counts")
    submitted = keys[1:]
    opt = g.choose(np.stack([records[j][0] for j in submitted]), words[submitted])
    if submitted[opt] != indices["oracle"] or (
        records[submitted[opt]][0].max() < records[seen][0].max()
    ) != bool(row["helpful"]):
        raise ValueError("Invalid upper bound")
    return {k: records[j] for k, j in indices.items()}, {k: bad[j] for k, j in indices.items()}


def compare(peaks, left, right):
    def stack(key):
        return np.stack([peaks[k] for k in GROUPS.get(key, [key])])

    diff = stack(left) - stack(right)
    if diff.shape[1] != N:
        raise ValueError("Need all requests")
    paired = diff.sum(0)
    per_site = diff.mean(0).reshape(-1, q.BANDS).mean(1) / SCALE
    places = per_site.reshape(len(q.OFFSETS), 8)
    return dict(
        left=left,
        right=right,
        mean=float(per_site.mean()),
        seed=(diff.mean(1) / SCALE).tolist(),
        installations=per_site.tolist(),
        by_register=places.mean(0).tolist(),
        offsets=places.mean(1).tolist(),
        omitted=[float(np.delete(places, i, axis=0).mean()) for i in range(len(places))],
        better=int((paired < 0).sum()),
        tied=int((paired == 0).sum()),
        worse=int((paired > 0).sum()),
    )


def grade(rows, probes, blocked, picks, probs):
    if (
        [r["id"] for r in rows] != list(range(N))
        or set(picks["actions"]) != set(m.METHODS)
        or set(picks["words"]) != set(m.METHODS)
        or set(probs) != set(a.TESTERS)
        or any(len(v) != N for v in picks["actions"].values())
        or picks["actions"]["base"] != picks["actions"]["additive"]
    ):
        raise ValueError("Missing results or changed baseline")
    items = [checked(row, p, blocked, picks) for row, p in zip(rows, probes, strict=True)]
    data = {k: np.stack([v[k] for v, _ in items]) for k in ("incumbent", *METHODS)}
    base = data["incumbent"][:, 0].max(1)
    possible = np.maximum(0, base - data["oracle"][:, 0].max(1))
    results = {}
    peaks = {"incumbent": base}
    for k in METHODS:
        raw = data[k]
        trial = raw[:, 0].max(1)
        adopted = trial < base
        final = np.where(adopted[:, None, None], raw, data["incumbent"])
        valid = np.array([not bad[k] for _, bad in items])
        peaks[k] = final[:, 0].max(1)
        gain = base - peaks[k]
        results[k] = dict(
            trial=float(trial.mean() / SCALE),
            peak=float(peaks[k].mean() / SCALE),
            mean=float(final[:, 0].mean() / SCALE),
            gain=float(gain.mean() / SCALE),
            fraction=float(gain.mean() / possible.mean()) if possible.any() else None,
            adopted=int(adopted.sum()),
            harm_if_forced=int((trial > base).sum()),
            no_gain_when_possible=int(((possible > 0) & ~adopted).sum()),
            max_gain=int(((possible > 0) & (gain == possible)).sum()),
            unbalanced=int((~valid).sum()),
            missed=int(raw[:, 1].sum()),
            clipped=int(raw[:, 2].sum()),
            accepted_unbalanced=int(((~valid) & adopted).sum()),
            final_missed=int(final[:, 1].sum()),
            final_clipped=int(final[:, 2].sum()),
        )
        if k != "oracle":
            res = results[k]
            res["changed_from_additive"] = sum(
                x != y
                for x, y in zip(picks["actions"][k], picks["actions"]["additive"], strict=True)
            )
            res["distinct"] = len(set(picks["words"][k]))
    testers = {}
    for k in a.TESTERS:
        attacks = probs[k]
        if (
            attacks.shape != (N, 8)
            or np.any(attacks < 0)
            or not np.allclose(attacks.sum(1), 1, rtol=0, atol=1e-9)
            or attacks.argmax(1).tolist() != picks["testers"][k]
        ):
            raise ValueError("Invalid tester choices")
        key = k.replace("tester", "league")
        trial = data[key][:, 0]
        active = trial.max(1) < base
        target = trial == trial.max(1, keepdims=True)
        hard = target[np.arange(N), attacks.argmax(1)]
        testers[k] = dict(
            accepted=int(active.sum()),
            hard=int((hard & active).sum()),
            expected=float((attacks * target)[active].sum()),
            uniform=float(target[active].sum() / 8),
            choices=np.bincount(attacks.argmax(1), minlength=8).tolist(),
        )
    compare_to = [*g.BASELINES, "supervised", "direct", "raw", "oracle", "incumbent"]
    return dict(
        questions=N,
        drawings=N * (K + g.ACTIONS),
        readings=N * (K + g.ACTIONS) * 512 * 8,
        incumbent=float(base.mean() / SCALE),
        possible=int((possible > 0).sum()),
        helpful=sum(r["helpful"] for r in rows),
        missed=sum(r["missed"] for r in rows),
        clipped=sum(r["clipped"] for r in rows),
        illegal=sum(r["illegal"] for r in rows),
        methods=results,
        testers=testers,
        paired={name: compare(peaks, "league", name) for name in compare_to},
    )
