"""Replay the 512-angle combination experiment from signed error ticks on a CPU."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import combination_actions as act
from . import pattern_results as w

q, a = act.q, act.a
c, game = q.c, q.game
ROWS = 2 * c.ANGLES
SCALE = 2 * c.DENOM
HINDSIGHT = "hindsight"
ALL = (*act.ENTRIES, HINDSIGHT)
SEEDS = game.SEEDS
GROUPS = {
    order + "/" + role: [order + "/" + a.label(seed, role) for seed in SEEDS]
    for order in q.ORDERS
    for role in a.ARMS[:3]
}


def solution(terms, blocked, reverse=False):
    """Minimum mean over the eight loads, including the seam and all exclusions."""
    if (
        terms.shape != (8, 16, 256)
        or terms.dtype != np.int64
        or terms.min() < 0
        or terms.max() > ROWS * c.MISS**2
    ):
        raise ValueError("Expected exact two-phase costs")
    # An exact constant along a tooth axis adds no constraint. Dropping only
    # those axes avoids filling a four-position factor on an empty window.
    factors = []
    for scope, plane in zip(c.WINDOWS, terms.sum(0), strict=True):
        costs = plane.reshape((4,) * 4)
        sites = list(scope)
        for i in range(3, -1, -1):
            first = costs.take(0, axis=i)
            if np.all(costs == np.expand_dims(first, i)):
                costs = first
                sites.pop(i)
        factors.append({tuple(sites): costs.reshape(-1).tolist()})
    return c.optimum(c.merged(factors), blocked, reverse=reverse)


def measure(terms, probe, word, signed, blocked):
    """Require complete signed rotations and match the sum before adding imbalance."""
    if signed.shape != (ROWS, 8) or signed.dtype != np.dtype("<i4") or probe.phases != 2:
        raise ValueError("Expected 512 signed observations at each of eight loads")
    seq = q.digits(word)
    diffs = seq != probe.start
    conflicts = int((diffs[c.WIN].sum(1) > 1).sum())
    illegal = game.read(word) in blocked
    result = c.per_load(signed, illegal)
    due = int(illegal) * probe.fine
    observed = q.observed(terms, seq[None])[0]
    if result["cost"] != (observed + due).tolist():
        raise ValueError("Whole-turn and four-tooth sums disagree")
    deviation = observed - probe.add(seq[None])[0]
    if not conflicts and deviation.any():
        raise ValueError("A sum of separated edits must agree for all eight loads")
    return dict(**result, edits=int(diffs.sum()), overlap=conflicts, interaction=deviation.tolist())


def at_site(site, tables, submissions, probes, blocked, reverse=False):
    """Read the phase tables jointly and score all actions before reporting summaries."""
    game.integer(site, len(q.LOCATIONS))
    if (
        len(tables) != 2
        or set(submissions) != set(act.ENTRIES)
        or len(probes) != q.BANDS
        or any(len(items) != q.BANDS for items in submissions.values())
    ):
        raise ValueError("Missing phase, proposal or probe")
    terms = sum(c.windows(t.sums()) for t in tables)
    if terms.shape != (36, 16, 256):
        raise ValueError("Expected all 36 signed load settings")
    cache = {}
    results = []
    for j, probe in enumerate(probes):
        index = site * q.BANDS + j
        band = c.band(terms, j)
        if probe.pack() != q.Feedback.measure(probe.draft, band, 2).pack():
            raise ValueError("Wrong signed single-edit measurements")
        target = solution(band, blocked, reverse)
        chosen = {key: words[j] for key, words in submissions.items()}
        if chosen["draft"] != probe.draft:
            raise ValueError("Draft changed")
        chosen[HINDSIGHT] = target["word"]
        grades = {}
        for word in sorted(set(chosen.values())):
            if word not in cache:
                cache[word] = np.stack([t.at(word) for t in tables], 1).reshape(ROWS, 36)
            signed = c.band(cache[word].T, j).T
            grade = measure(band, probe, word, signed, blocked)
            if not grade["illegal"] and sum(grade["cost"]) < target["cost"]:
                raise ValueError("Found a lower feasible cost than the proposed optimum")
            grades[word] = grade
        winner = grades[chosen[HINDSIGHT]]
        if winner["illegal"] or sum(winner["cost"]) != target["cost"]:
            raise ValueError("Hindsight objective disagrees with signed errors")
        for key in ("draft", "single", "separate"):
            if grades[chosen[key]]["overlap"]:
                raise ValueError("A separated control shared a window")
        results.append(dict(id=index, selected=chosen, results=grades, hindsight=target))
    return results


def summarize(rows, keys):
    """Average with equal weight per request and seed. Retain every invalid drawing."""
    if not rows or not keys or any(k not in ALL for k in keys):
        raise ValueError("Empty or unknown policy")
    pairs = [(row, k) for row in rows for k in keys]
    n = len(pairs)
    entries = [w.observed(row, k) for row, k in pairs]
    words = [row["selected"][k] for row, k in pairs]
    target = [row["selected"][HINDSIGHT] for row, k in pairs]
    correct = [
        sum(x == y for x, y in zip(w1, w2, strict=True))
        for w1, w2 in zip(words, target, strict=True)
    ]
    usable = [e for e in entries if w.complete(e)]
    return dict(
        submissions=n,
        unique=len(set(words)),
        matched_digits=sum(correct),
        exact=correct.count(16),
        optimal_cost=sum(
            not e["illegal"] and sum(e["cost"]) == row["hindsight"]["cost"]
            for e, (row, _) in zip(entries, pairs, strict=True)
        ),
        changed_digits=sum(e["edits"] for e in entries),
        overlaps=sum(e["overlap"] > 0 for e in entries),
        nonadditive=sum(any(e["interaction"]) for e in entries),
        mean_max_interaction=sum(max(map(abs, e["interaction"])) for e in entries) / (n * SCALE),
        illegal=sum(e["illegal"] for e in entries),
        failed=sum(bool(sum(e["missed"])) for e in entries),
        complete=len(usable),
        angles=n * 8 * ROWS,
        missing=sum(sum(e["missed"]) for e in entries),
        clipped=sum(sum(e["clipped"]) for e in entries),
        mean=sum(sum(e["cost"]) for e in entries) / (n * 8 * SCALE),
        worst=sum(map(w.worst, entries)) / (n * SCALE),
        rms=math.sqrt(sum(sum(e["unclipped"]) for e in usable) / (len(usable) * 8 * SCALE))
        if usable
        else None,
        worst_loads=dict(
            sorted(Counter(str(e["cost"].index(w.worst(e))) for e in entries).items())
        ),
    )


def pair(rows, left, right):
    """Compare within a request and seed. Count wins on the seed sum per request."""
    if not rows or not left or len(left) != len(right):
        raise ValueError("Need nonempty, equally long pairs")
    change = 0
    mean = 0
    diffs = []
    for row in rows:
        delta = 0
        for i, j in zip(left, right, strict=True):
            x, y = w.observed(row, i), w.observed(row, j)
            delta += w.worst(x) - w.worst(y)
            mean += sum(x["cost"]) - sum(y["cost"])
            change += int(row["selected"][i] != row["selected"][j])
        diffs.append(delta)
    n = len(rows) * len(left)
    return dict(
        requests=len(rows),
        pairs=n,
        changed=change,
        lower=sum(v < 0 for v in diffs),
        higher=sum(v > 0 for v in diffs),
        tied=diffs.count(0),
        worst_ticks=sum(diffs),
        worst=sum(diffs) / (n * SCALE),
        mean=mean / (8 * n * SCALE),
    )


def summary(rows):
    groups = {k: [k] for k in ALL}
    groups.update(GROUPS)
    primary = GROUPS["ranked/league"]
    competitors = {
        k: [k] * len(SEEDS) for k in (*q.ARMS, "ranked/base", "physical/base", HINDSIGHT)
    }
    competitors.update(GROUPS)
    return dict(
        policies={k: summarize(rows, v) for k, v in groups.items()},
        primary=pair(rows, primary, competitors["independent"]),
        ranked_league_minus={k: pair(rows, primary, v) for k, v in competitors.items()},
        ranked_minus_physical={
            key: pair(rows, GROUPS["ranked/" + key], GROUPS["physical/" + key])
            for key in a.ARMS[:3]
        },
        per_seed={key: pair(rows, [key], ["independent"]) for key in act.MAKERS},
    )


def attacks(rows, indices, probs):
    """Rows contain twice the Whole Pattern angular count. Use the corresponding scale."""
    if set(indices) != set(act.TESTERS) or set(probs) != set(indices):
        raise ValueError("Incomplete tester actions")
    result = {}
    for key in act.TESTERS:
        maker = key.replace("/tester-", "/league-")
        report = w.attacks(rows, maker, indices[key], probs[key])
        for label in ("chosen", "uniform", "stochastic", "worst"):
            report[label] /= 2
        # Subtract first using integer ticks, without cancellation on close loads.
        differences = [
            w.worst(w.observed(row, maker)) - w.observed(row, maker)["cost"][action]
            for row, action in zip(rows, indices[key], strict=True)
        ]
        report["regret"] = sum(differences) / (len(rows) * SCALE)
        if min(differences) < 0:
            raise ValueError("Tester beat the worst load")
        result[key] = report
    return result


def grade(rows, submissions, indices, probs):
    if len(rows) != act.N or set(submissions) != set(act.ENTRIES):
        raise ValueError("Incomplete experiment")
    for i, row in enumerate(rows):
        words = row["selected"]
        if (
            row["id"] != i
            or set(words) != set(ALL)
            or set(words.values()) != set(row["results"])
            or words[HINDSIGHT] != row["hindsight"]["word"]
            or any(words[k] != seq[i] for k, seq in submissions.items())
        ):
            raise ValueError("Results changed a submitted drawing")
    size = q.BANDS * len(game.REGISTERS)
    offsets = [
        dict(offset=list(offset), **summary(rows[i * size : (i + 1) * size]))
        for i, offset in enumerate(q.OFFSETS)
    ]
    report = summary(rows)
    if sum(r["primary"]["worst_ticks"] for r in offsets) != report["primary"]["worst_ticks"]:
        raise ValueError("Missing displacement")
    return dict(**report, offsets=offsets, testers=attacks(rows, indices, probs))


def check_row(row, probe, blocked):
    """Check a saved row without the private tables. This cannot prove optimality."""
    if (
        probe.phases != 2
        or set(row["selected"]) != set(ALL)
        or row["selected"]["draft"] != probe.draft
        or set(row["results"]) != set(row["selected"].values())
    ):
        raise ValueError("Different submitted drawings")
    target = row["hindsight"]
    if (
        target["word"] != row["selected"][HINDSIGHT]
        or game.read(target["word"]) in blocked
        or type(target["skipped"]) is not int
        or not 0 <= target["skipped"] <= len(blocked)
        or type(target["cost"]) is not int
        or target["cost"] < 0
        or sum(row["results"][target["word"]]["cost"]) != target["cost"]
    ):
        raise ValueError("Invalid target record")
    for word, val in row["results"].items():
        seq = q.digits(word)
        edits = seq != probe.start
        overlap = int((edits[c.WIN].sum(1) > 1).sum())
        illegal = game.read(word) in blocked
        if (
            val["illegal"] is not illegal
            or val["edits"] != int(edits.sum())
            or val["overlap"] != overlap
            or any(
                len(val[k]) != 8 for k in ("cost", "unclipped", "missed", "clipped", "interaction")
            )
            or (not illegal and sum(val["cost"]) < target["cost"])
        ):
            raise ValueError("Invalid saved design")
        predicted = probe.add(seq[None])[0].tolist()
        for i, expect in enumerate(predicted):
            paid, raw, miss, clip, error = (
                val[k][i] for k in ("cost", "unclipped", "missed", "clipped", "interaction")
            )
            if any(type(v) is not int for v in (paid, miss, clip, error)) or not (
                0 <= miss <= ROWS and 0 <= clip <= ROWS - miss
            ):
                raise ValueError("Invalid unit or count")
            actual = paid - int(illegal) * probe.fine
            minimum = miss * c.MISS**2 + clip * c.CLIP**2
            maximum = miss * c.MISS**2 + (ROWS - miss) * c.CLIP**2
            if (
                not minimum <= actual <= maximum
                or error != actual - expect
                or (not overlap and error)
            ):
                raise ValueError("Inconsistent angular sum or edit estimate")
            if miss:
                if raw is not None:
                    raise ValueError("Unmeasured angle in RMS")
            elif (
                type(raw) is not int
                or raw > ROWS * c.MAX**2
                or (not clip and raw != actual)
                or raw < actual + clip * (2 * c.CLIP + 1)
            ):
                raise ValueError("Incorrect unclipped sum")
    if any(w.observed(row, key)["overlap"] for key in ("draft", "single", "separate")):
        raise ValueError("Incompatible control edits")
