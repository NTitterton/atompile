"""Score the registered paths, including all rejected designs and changed decisions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import neighbor_results as paired
from . import repair_series as x

g = x.g
OUT = Path("reports/three-repairs.json")
TAPE = OUT.with_name(OUT.name + ".gz")
LIMIT = 3_000_000


def counts(a, b):
    for mask in (a, b):
        if type(mask) is not int or not 0 <= mask <= x.s.ALL:
            raise ValueError("Need 128 pass bits")
    up = (b & ~a).bit_count()
    down = (a & ~b).bit_count()
    return up, down, up - down


def trajectory(draft, path, screen, masks):
    """Install according to the screen, then regrade that path without a new selection."""
    if len(path) != len(x.ROUNDS):
        raise ValueError("Incomplete attempts")
    base = masks[draft]
    current = draft
    seen = {draft}
    history = []
    for item in path:
        if item["parent"] != current or type(item["accepted"]) is not bool:
            raise ValueError("Changed installed drawing")
        target = item["target"]
        action = item["action"]
        legal = item["eligible"]
        if (
            type(legal) is not str
            or len(legal) != 12
            or set(legal) - set("0123456789abcdef")
            or target is not None
            and (
                target in seen
                or type(action) is not int
                or action not in range(g.ACTIONS)
                or not int(legal, 16) & (1 << action)
                or g.edits(current)[1 + action] != target
            )
            or target is None
            and (action is not None or int(legal, 16))
        ):
            raise ValueError("Repeated or illegal proposal")
        candidate = target if target is not None else current
        up, down, net = counts(screen[current], screen[candidate])
        selected = candidate if net > 0 else current
        if (
            item["accepted"] != (net > 0)
            or item["installed"] != selected
            or item["gain"] != up
            or item["loss"] != down
            or item["starts"] != screen[selected].bit_count()
        ):
            raise ValueError("Screen and recorded decisions disagree")
        better, worse, delta = counts(masks[current], masks[candidate])
        gained, lost, change = counts(base, masks[selected])
        history.append(
            dict(
                parent=current,
                proposal=target,
                installed=selected,
                attempted=target is not None,
                accepted=net > 0,
                preferred=delta > 0,
                delta=delta,
                increase=better,
                decrease=worse,
                proposed_from_initial=masks[candidate].bit_count() - base.bit_count(),
                installed_from_initial=change,
                gained=gained,
                lost=lost,
                starts=masks[selected].bit_count(),
            )
        )
        current = selected
        seen.add(candidate)
    return history


def changes(values):
    counts = Counter(values)
    return dict(
        mean=sum(values) / len(values),
        total=sum(values),
        positive=sum(v > 0 for v in values),
        unchanged=counts[0],
        negative=sum(v < 0 for v in values),
        histogram={str(k): v for k, v in sorted(counts.items())},
    )


def summary(rows, initial, masks):
    def add(field):
        return sum(r[field] for r in rows)

    values = [r["installed_from_initial"] for r in rows]
    by_condition = [
        sum(
            (masks[r["installed"]] & bits).bit_count() - (masks[w] & bits).bit_count()
            for w, r in zip(initial, rows, strict=True)
        )
        for bits in x.s.TYPES
    ]
    if (
        sum(by_condition) != sum(values)
        or sum(values) != add("gained") - add("lost")
        or add("starts") != sum(masks[w].bit_count() for w in initial) + sum(values)
    ):
        raise ValueError("Inconsistent start accounting")
    return dict(
        starts=add("starts"),
        tried=add("attempted"),
        installed=add("accepted"),
        revised_accepts=add("preferred"),
        rejected_but_improves=sum(r["preferred"] and not r["accepted"] for r in rows),
        accepted_but_flat=sum(r["accepted"] and r["delta"] == 0 for r in rows),
        accepted_but_drops=sum(r["accepted"] and r["delta"] < 0 for r in rows),
        step=changes([r["delta"] for r in rows]),
        proposed=changes([r["proposed_from_initial"] for r in rows]),
        gain=changes(values),
        recovered=add("gained"),
        lost=add("lost"),
        by_condition=by_condition,
    )


def match(left, right):
    pairs = list(zip(left, right, strict=True))
    return dict(
        **paired.contrast(
            [a["installed_from_initial"] for a in left],
            [b["installed_from_initial"] for b in right],
            interval=len(left) > 1,
        ),
        same_parent=sum(a["parent"] == b["parent"] for a, b in pairs),
        same_proposal=sum(a["proposal"] == b["proposal"] for a, b in pairs),
        same_installed=sum(a["installed"] == b["installed"] for a, b in pairs),
    )


def panel(drafts, paths, screen, masks, *, direct=False):
    methods = x.REPLAY if direct else x.POLICIES
    n = 1 if direct else x.N
    if (
        type(direct) is not bool
        or len(drafts) != n
        or len(set(drafts)) != n
        or set(paths) != set(methods)
        or any(len(group) != n for group in paths.values())
    ):
        raise ValueError("Use the registered drafts and complete policies")
    unique = set(drafts) | {
        item["target"]
        for group in paths.values()
        for path in group
        for item in path
        if item["target"] is not None
    }
    if set(screen) != unique or set(masks) != unique:
        raise ValueError("Need exactly the measured words")
    per_policy = {
        k: [trajectory(w, row, screen, masks) for w, row in zip(drafts, paths[k], strict=True)]
        for k in methods
    }
    rounds = []
    for j in x.ROUNDS:
        current = {k: [row[j - 1] for row in per_policy[k]] for k in methods}
        bookings = {k: summary(current[k], drafts, masks) for k in methods}
        comparisons = {
            left + "-minus-" + right: match(current[left], current[right])
            for left, right in x.PAIRS
            if left in methods and right in methods
        }
        rounds.append(dict(attempt=j, policies=bookings, contrasts=comparisons))
    total = sum(v["tried"] for row in rounds for v in row["policies"].values())
    return dict(
        drafts=n,
        initial=sum(masks[w].bit_count() for w in drafts),
        attempts=total,
        no_move=n * len(methods) * len(x.ROUNDS) - total,
        unique=len(unique),
        launches=len(unique) * x.s.N,
        starts_changed=sum((masks[w] ^ screen[w]).bit_count() for w in unique),
        bootstrap=None
        if direct
        else dict(draws=paired.SAMPLES, seed=paired.SEED, unit="initial drawing"),
        rounds=rounds,
        final=rounds[-1]["contrasts"]["league-minus-original"],
    ), per_policy
