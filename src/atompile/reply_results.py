"""Pair decisions before grading them. Positive means more cost saved by the left policy."""

from __future__ import annotations

import numpy as np

from . import feedback_results as ref
from . import reply_actions as m

g, N, COST = m.g, m.N, ref.COST
CONTROLS = ("league", "direct", "supervised", "additive")
NAMES = (*m.ROLES, *CONTROLS)


def player(mode, seed, role):
    if role in m.ROLES:
        return m.key(mode, seed, role)
    if role == "additive":
        return role
    return ref.m.key(mode, mode, ref.m.a.label(seed, role))


def project(mode):
    """Use the Pair Trial physical checker once for each prompt and set of nine designs."""
    names = ref.mapping(mode, mode)
    for s in m.SEEDS:
        # These are slots for the physical checker, independent of how a player learned.
        for slot, branch in (("league", "reply"), ("direct", "floor")):
            names[ref.m.a.label(s, slot)] = m.key(mode, s, branch)
    return names


def join(earlier, picks):
    return dict(
        incumbent=earlier["incumbent"],
        **{k: {**earlier[k], **picks[k]} for k in ("actions", "words")},
    )


def measure(i, probe, results, previous, combined):
    """Only publish measurements of genuinely new requests for a pair."""
    if previous["id"] != i:
        raise ValueError("Unmatched placement")
    records = {x["index"]: x for x in previous["records"]}
    seen = set(records)
    for mode in m.MODES:
        part = ref.subset(combined, i, project(mode))
        row = ref.old.measure(0, probe, results, part)
        for item in row.pop("records"):
            if records.setdefault(item["index"], item) != item:
                raise ValueError("Different reading for the same drawing")
        if dict(row, id=i) != {k: v for k, v in previous.items() if k != "records"}:
            raise ValueError("Different neighborhood digest or census")
    return dict(
        id=i, sha256=previous["sha256"], added=[records[j] for j in sorted(set(records) - seen)]
    )


def checked(row, extra, probe, blocked, earlier, combined):
    i = g.game.integer(row["id"], N)
    if (
        extra["id"] != i
        or extra["sha256"] != row["sha256"]
        or set(extra) != {"id", "sha256", "added"}
    ):
        raise ValueError("Different measurement panel")
    data, bad = ref.checked(row, probe, blocked, earlier)
    positions = g.KNOWN + g.order(probe)[1]
    records = {x["index"]: x for x in row["records"]}
    used = set(records)
    expected = {
        int(positions[g.game.integer(combined["actions"][k][i], g.ACTIONS)]) for k in m.DESIGNERS
    }
    if [x["index"] for x in extra["added"]] != sorted(expected - used):
        raise ValueError("Missing or repeated trial")
    records.update({x["index"]: x for x in extra["added"]})
    for mode in m.MODES:
        names = project(mode)
        part = ref.subset(combined, i, names)
        keys = {
            row["incumbent"],
            int(positions[row["oracle"]]),
            *(int(positions[x[0]]) for x in part["actions"].values()),
        }
        actual, invalid = ref.old.checked(
            dict(row, id=0, records=[records[j] for j in sorted(keys)]), probe, blocked, part
        )
        for k, x in actual.items():
            label = names.get(k, k)
            if label in data and (not np.array_equal(data[label], x) or bad[label] != invalid[k]):
                raise ValueError("Inconsistent common response")
            data[label], bad[label] = x, invalid[k]
    if any(sum(sum(x[k]) for x in records.values()) > row[k] for k in ("missed", "clipped")):
        raise ValueError("Incompatible angle counts")
    return data, bad


def mean(x):
    return sum(map(int, x.flat)) / (COST * x.size) if x.size else None


def compare(left, right, choices, values, possible):
    """Every column has the same 15 bands, 8 registers, 2 radii and 4 directions."""
    a, b = values[left], values[right]
    diff = a - b
    if (
        diff.shape != (3, N)
        or diff.dtype != np.int64
        or possible.shape != (N,)
        or any(choices[k].shape != diff.shape for k in (left, right))
        or any((v < 0).any() or (v > possible).any() for v in (a, b))
    ):
        raise ValueError("Wrong treatment, units or bounds")
    same = choices[left] == choices[right]
    if np.any(same & (diff != 0)):
        raise ValueError("Same trial earned different gain")
    avg = diff.mean(axis=0).reshape(2, 4, 8, 15) / COST
    offsets = avg.mean((2, 3))
    used = diff.sum(0)
    helped = (a > 0) | (b > 0)
    return dict(
        left=left,
        right=right,
        gain=mean(diff),
        total_units=sum(map(int, diff.flat)),
        denominator=int(COST * diff.size),
        seeds=(diff.mean(1) / COST).tolist(),
        same=int(same.sum()),
        same_by_seed=same.sum(1).tolist(),
        wins=int((diff > 0).sum()),
        ties=int((diff == 0).sum()),
        losses=int((diff < 0).sum()),
        request_wins=int((used > 0).sum()),
        request_ties=int((used == 0).sum()),
        request_losses=int((used < 0).sum()),
        changed=mean(diff[~same]),
        possible=mean(diff[:, possible > 0]),
        either_improved=mean(diff[helped]),
        either_count=int(helped.sum()),
        offsets=offsets.ravel().tolist(),
        radius=offsets.mean(1).tolist(),
        direction=offsets.mean(0).tolist(),
        omitted=[float(np.delete(offsets, j, axis=1).mean()) for j in range(4)],
        sites=avg.mean(3).ravel().tolist(),
        bands=avg.mean((0, 1, 2)).tolist(),
        registers=avg.mean((0, 1, 3)).tolist(),
    )


def analysis(mode, combined, rows, base, possible):
    methods, values, choices = {}, {}, {}
    for role in NAMES:
        names = [player(mode, s, role) for s in m.SEEDS]
        choices[role] = np.array([combined["actions"][k] for k in names])
        scores = np.stack([np.stack([r[k] for r, _ in rows]) for k in names])
        trial = scores[:, :, 0, :].max(2)
        invalid = np.array([[b[k] for _, b in rows] for k in names], dtype=bool)
        lift = values[role] = np.maximum(base - trial, 0)
        if np.any(lift > possible):
            raise ValueError("Better than the exhaustive upper bound")
        helped = lift > 0
        methods[role] = dict(
            gain=mean(lift),
            by_seed=(lift.mean(1) / COST).tolist(),
            final=mean(base - lift),
            without_fallback=mean(base - trial),
            fraction=sum(map(int, lift.flat)) / (3 * sum(map(int, possible)))
            if possible.any()
            else None,
            helped=int(helped.sum()),
            helped_by_seed=helped.sum(1).tolist(),
            best=int((helped & (lift == possible)).sum()),
            harmful=int((trial > base).sum()),
            illegal=int(invalid.sum()),
            accepted_illegal=int((invalid & helped).sum()),
            missed=int(scores[:, :, 1, :].sum()),
            clipped=int(scores[:, :, 2, :].sum()),
            edits=len(set(word for k in names for word in combined["words"][k])),
        )
    paired = {
        k: {other: compare(k, other, choices, values, possible) for other in CONTROLS}
        for k in m.ROLES
    }
    paired["reply"]["floor"] = compare("reply", "floor", choices, values, possible)
    return dict(methods=methods, paired=paired)


def grade(old, added, probes, blocked, earlier, picks):
    if len(probes) != N or any([r["id"] for r in seq] != list(range(N)) for seq in (old, added)):
        raise ValueError("Expected complete placement grid")
    ref.m.validated(earlier)
    m.verify(picks, earlier, probes)
    combined = join(earlier, picks)
    items = [
        checked(x, y, p, blocked, earlier, combined)
        for x, y, p in zip(old, added, probes, strict=True)
    ]
    base = np.array([row["incumbent"][0].max() for row, _ in items])
    possible = np.maximum(base - np.array([row["oracle"][0].max() for row, _ in items]), 0)
    details = {mode: analysis(mode, combined, items, base, possible) for mode in m.MODES}
    return dict(
        questions=N,
        possible=int((possible > 0).sum()),
        incumbent=mean(base),
        maximum_gain=mean(possible),
        paired_decisions=N * 3,
        added=sum(len(row["added"]) for row in added),
        ties=picks["ties"],
        primary=details["plain"]["paired"]["reply"]["league"],
        modes=details,
    )
