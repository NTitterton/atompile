"""Attribute the loss of a strict win to three controlled changes in the solver."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from . import protected_panels as panel

PIN = "33ddfab8e9a87f69bd66dd0c7d99f260c8af0146c3bc39bd4dd1d439ac429928"
CFG = Path("configs/repair-sensitivity.json")
LEVELS = tuple(f"{i:03b}" for i in range(8))
FACTORS = ("contact_grid", "inertia", "step")
BEFORE = "000"
AFTER = "111"
EXTRA = "1.25fs"
s = panel.screen


def settings(path=CFG):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 6000:
        raise ValueError("Expected a local protocol")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Wrong sensitivity protocol")
    return json.loads(raw)


def wins(first, second):
    if any(type(v) is not int or not 0 <= v <= s.ALL for v in (first, second)):
        raise ValueError("Expected two unsigned start masks")
    return bool(first != second and first & second == first)


def choose(cfg, drafts, decisions, initial, edits, refined):
    """An edit may win for both players. Different winners can share a draft."""
    trials = {}
    masks = {}
    for i, word in enumerate(drafts):
        block, j = divmod(i, panel.SIZE)
        old, record = initial[block][j]
        if word != old:
            raise ValueError("Unexpected draft order")
        variants = panel.game.edits(word)
        first = s.Outcome.unpack(record)
        for player in cfg["choices"]:
            index = decisions[player][i]
            if type(index) is not int or not 0 <= index < 48:
                raise ValueError("Illegal action")
            new, value = edits[block][48 * j + index]
            if variants[1 + index] != new:
                raise ValueError("Different proposed change")
            second = s.Outcome.unpack(value)
            if not wins(first.passed, second.passed):
                continue
            key = (word, new)
            trials.setdefault(key, []).append(player)
            for name, row in ((word, record), (new, value)):
                if masks.setdefault(name, row) != row:
                    raise ValueError("Inconsistent action panel")
    cases = [[a, b, players] for (a, b), players in sorted(trials.items())]
    names = sorted(masks)
    finer = {w: (a, b) for w, a, b in refined if w in masks}
    if sorted(finer) != names:
        raise ValueError("Missing finer measurement")
    expected = {w: {BEFORE: masks[w], AFTER: finer[w][0], EXTRA: finer[w][1]} for w in names}
    counts = dict(
        drafts=len({a for a, b, p in cases}),
        proposals=len(cases),
        drawings=len(names),
        shared=sum(len(p) == 2 for _, _, p in cases),
        original_steps=sum(
            wins(*(s.Outcome.unpack(expected[w][AFTER]).passed for w in (a, b)))
            for a, b, _ in cases
        ),
        **{name: sum(name in p for a, b, p in cases) for name in cfg["choices"]},
    )
    if counts != cfg["expected"] or len(set(drafts)) != len(drafts):
        raise ValueError("Different accepted set")
    return cases, expected


def swap(bits, i):
    if bits not in LEVELS or type(i) is not int or not 0 <= i < 3 or bits[i] != "0":
        raise ValueError("Expected an unapplied solver setting")
    return bits[:i] + "1" + bits[i + 1 :]


def difference(a, b):
    return dict(losses=len(a - b), recoveries=len(b - a), net_loss=len(a) - len(b))


def attribution(scores):
    """Mean signed loss over all switch orders. Keep the integer numerators too."""
    if set(scores) != set(LEVELS):
        raise ValueError("Need all eight corners")
    totals = {name: 0 for name in FACTORS}
    paths = []
    for order in itertools.permutations(range(3)):
        losses = {}
        key = BEFORE
        for i in order:
            name = FACTORS[i]
            following = swap(key, i)
            delta = difference(scores[key], scores[following])
            losses[name] = delta
            totals[name] += delta["net_loss"]
            key = following
        paths.append(dict(order=[FACTORS[i] for i in order], changes=losses))
    if sum(totals.values()) != 6 * (len(scores[BEFORE]) - len(scores[AFTER])):
        raise ValueError("Total does not match the observed decrease")
    main = {
        name: difference(scores[BEFORE], scores[swap(BEFORE, i)]) for i, name in enumerate(FACTORS)
    }
    return dict(
        primary=main, paths=paths, total=totals, average={k: v / 6 for k, v in totals.items()}
    )


def grade(cases, records):
    """Work in proposal identities within a sample, never count shared edits twice."""
    if not cases or any(len(p) != 3 for p in cases):
        raise ValueError("Expected a nonempty proposal set")
    pairs = {(a, b) for a, b, q in cases}
    names = {w for pair in pairs for w in pair}
    if len(pairs) != len(cases) or not names <= records.keys():
        raise ValueError("Missing observations or duplicate repair")
    counts = {}
    successful = {}
    masks = {}
    for key in (*LEVELS, EXTRA):
        values = {w: s.Outcome.unpack(records[w][key]).passed for w in names}
        good = {(a, b) for a, b in pairs if wins(values[a], values[b])}
        successful[key] = good
        masks[key] = values
        counts[key] = dict(
            wins=len(good),
            still_a_gain=sum(bool(values[b] & ~values[a]) for a, b in pairs),
            broken=sum(bool(values[a] & ~values[b]) for a, b in pairs),
            passed=sum(row.bit_count() for row in values.values()),
            changed=sum((values[w] ^ masks[BEFORE][w]).bit_count() for w in names),
        )
    if successful[BEFORE] != pairs:
        raise ValueError("An initial failure entered the follow-up")
    high = masks[AFTER]
    other = masks[EXTRA]
    shared = {
        (a, b)
        for a, b in successful[AFTER] & successful[EXTRA]
        if (high[b] & ~high[a]) & (other[b] & ~other[a])
    }
    edges = {}
    for k in LEVELS:
        for i, c in enumerate(k):
            if c == "1":
                continue
            next_key = swap(k, i)
            edges[k + "-" + next_key] = dict(
                factor=FACTORS[i],
                **difference(successful[k], successful[next_key]),
                changed=sum((masks[k][w] ^ masks[next_key][w]).bit_count() for w in names),
            )
    return dict(
        drafts=len({a for a, b in pairs}),
        edits=len(pairs),
        drawings=len(names),
        starts=len(names) * s.N,
        results=counts,
        edges=edges,
        all_eight=len(set.intersection(*(successful[k] for k in LEVELS))),
        both_steps=len(successful[AFTER] & successful[EXTRA]),
        common=len(shared),
        **attribution({k: successful[k] for k in LEVELS}),
    )


def results(cfg, cases, reference, rows):
    names = sorted(reference)
    if [entry[0] for entry in rows] != names:
        raise ValueError("Different drawing order")
    records = {}
    for w, values in rows:
        if set(values) != set(LEVELS) or any(values[k] != reference[w][k] for k in (BEFORE, AFTER)):
            raise ValueError("Different original trace, mask or reserve")
        records[w] = {**values, EXTRA: reference[w][EXTRA]}
    summary = dict(pooled=grade(cases, records))
    for name in cfg["choices"]:
        summary[name] = grade([v for v in cases if name in v[2]], records)
    return summary


def check_inertia(inertia, rows):
    """Repeated identical binary settings must lead to the same trace."""
    import math

    if sorted(inertia) != [w for w, _ in rows]:
        raise ValueError("Missing inertia settings")
    changes = []
    altered = 0
    for name, record in rows:
        a, b = map(float.fromhex, inertia[name])
        if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
            raise ValueError("Invalid inertia")
        changes.append(abs(a - b) / a)
        mismatches = sum(record[k] != record[swap(k, 1)] for k in LEVELS if k[1] == "0")
        if a == b and mismatches:
            raise ValueError("Identical inertias gave distinct traces")
        altered += mismatches
    return dict(
        different=sum(v != 0 for v in changes), max_relative=max(changes), changed_traces=altered
    )
