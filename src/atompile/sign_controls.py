"""Require exact historical scores in the original groups and preserve mixed scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import evolved_players as evolved
from . import miss_transfer as t
from .fetch import digest

p, c, q = t.p, t.c, t.q
PILOT = Path("reports/miss-batch-pilot.json")
PILOT_PIN = "46bfe8a27427f5b343c439a1a4fcb6d05cd9b07002b37449e07b9f8f334e74c2"
STUDIES = {"miss": t, "evolved": evolved}
CHOICES = {"miss": t.CHOICES, "evolved": evolved.e.CHOICES}
GROUP = c.CONTEXTS[0] // len(p.SHIFTS)
WIDTH = len(p.SHIFTS) * 2 * p.COLS


def source():
    paths = (
        Path("src/atompile/sign_controls.py"),
        Path("src/nanollm/workshop/sign_controls.py"),
        Path("scripts/workshop/sign_controls.py"),
    )
    if any(f.is_symlink() or not f.is_file() for f in paths):
        raise ValueError("Missing control reader")
    return {str(f): digest(f) for f in paths}


def report(study):
    if study not in STUDIES:
        raise ValueError("Unknown study")
    return Path(f"reports/sign-controls-{study}.json")


def mapping(panel, old):
    _, index, controls = q.deck(panel["cases"], old)
    if (
        not controls
        or controls != panel["control"]
        or index != panel["index"]
        or max(controls) >= GROUP
        or GROUP != 96
        or 4 * len(p.SHIFTS) != p.GROUP
    ):
        raise ValueError("Changed controls or historical group")
    return controls


def history(doc):
    prior, schedules = t.m.locked(q.SCHEDULE)
    old = prior["evaluation"]
    ids = mapping(doc["panel"], old)
    pred = t.m.checked(p.PRED, schedules["inputs"][str(p.PRED)])
    known = c.read_archive(pred["archive"])
    contexts = t.m.checked(p.TOKENS, q.TOKENS)
    c.validate_runs(pred["job"], pred["runs"], known, contexts)
    prefix = pred["runs"][0][0]["prefix"]
    return old, ids, known, prefix, prior["training"]


def compare(tape, ids, known):
    """Binary equality, including signed zeros. Report changes in the mixed grouping."""
    mixed = t.unpack(tape)
    previous = c.unpack(known)
    if not 6 <= len(ids) < q.ROWS or sorted(set(ids)) != ids or min(ids) < 0 or max(ids) >= GROUP:
        raise ValueError("Expected historical control indices")
    measured = {}
    for key in c.order(False):
        a = mixed[key].reshape(q.ROWS, WIDTH)[-len(ids) :]
        b = previous[key].reshape(p.TEST, WIDTH)[ids]
        changes = a.view("<u4") != b.view("<u4")
        measured[key] = dict(
            differences=int(changes.sum()),
            wheels=int(changes.any(1).sum()),
            max_abs=float(np.max(np.abs(a.astype(float) - b))),
        )
    return dict(
        players=measured,
        changed=sum(x["differences"] for x in measured.values()),
        peak=max(x["max_abs"] for x in measured.values()),
        total=len(ids) * WIDTH * len(measured),
    )


def effect(mixed, reference):
    """Did mixed grouping change the first sign? This uses no new labels."""
    old, ids, known, _, training = reference
    k = len(p.SHIFTS)
    subset = [old[i] for i in ids]
    width = k * len(ids)
    left = {name: b[-width:] for name, b in t.unpack(mixed).items()}
    right = {
        name: b.reshape(p.TEST, k, 2 * p.COLS)[ids].reshape(width, -1)
        for name, b in c.unpack(known).items()
    }
    before = t.decide(subset, right, training)
    after = t.decide(subset, left, training)
    decisions = {}
    for field, players, inspect in (
        ("probabilities", (*t.m.TRAINED, "base"), False),
        ("inspection", t.m.TRAINED, True),
    ):
        for name in players:
            a, b = before[field][name], after[field][name]
            orders = [
                (t.m.ranked(u, inspect), t.m.ranked(v, inspect)) for u, v in zip(a, b, strict=True)
            ]
            peak = max(
                abs(round(x * 10**11) - round(y * 10**11))
                for u, v in zip(a, b, strict=True)
                for x, y in zip(u, v, strict=True)
            )
            decisions[("inspect-" if inspect else "") + name] = dict(
                first=sum(u[0] != v[0] for u, v in orders),
                changed=sum(u != v for u, v in orders),
                max_change=peak / 10**11,
            )
    return decisions


def pilot(pin, doc):
    record = t.m.checked(PILOT, PILOT_PIN, t.LIMIT)
    if (
        record["version"] != "miss-batch-pilot-1"
        or record["questions"] != pin
        or len(record["runs"]) != 2
    ):
        raise ValueError("Missing original mixed pass")
    first, second = record["runs"]
    for reverse, item in enumerate((first, second)):
        t.inspect(item, pin, doc, bool(reverse), record["mixed"])
    if first["prefix"]["sha256"] != second["prefix"]["sha256"]:
        raise ValueError("Disagreeing pilot prefixes")
    t.unpack(record["mixed"])
    return record["mixed"], first["prefix"]["sha256"]


def bind(study, pin, doc, mixed, combined, runs, reference):
    """Reconstruct the splice boundary without trusting a stored count or grade."""
    _, ids, known, prefix, _ = reference
    n = q.ROWS - len(ids)
    if n != len(set(doc["panel"]["index"])) or len(runs) != 2:
        raise ValueError("Different count of new inputs or traversals")
    m, a = t.unpack(mixed), t.unpack(combined)
    for key in c.order(False):
        limit = n * len(p.SHIFTS)
        if m[key][:limit].tobytes() != a[key][:limit].tobytes():
            raise ValueError("A new score changed")
    if compare(combined, ids, known)["changed"]:
        raise ValueError("A historical score changed")
    marker = runs[0]["prefix"]["sha256"]
    links = runs[0]["groups"]["shared"]
    if len(links) != len(ids) or any(not t.fingerprint(x) for x in links):
        raise ValueError("Missing shared activations")
    if study == "miss" and (mixed, marker) != pilot(pin, doc):
        raise ValueError("Changed pilot scores or activations")
    check = dict(
        version="sign-groups-1",
        study=study,
        code=source(),
        historical=c.stamp(known["0"]),
        mixed=t.stamp(mixed),
        controls=ids,
        shared=links,
    )
    for reverse, note in enumerate(runs):
        t.inspect(note, pin, doc, bool(reverse), combined)
        info = note["groups"]
        prior = info["prefix"]
        if (
            note["prefix"]["sha256"] != marker
            or p.encode(info) != p.encode(dict(check, prefix=prior))
            or prior["plan"] != prefix["plan"]
            or prior["sha256"] != prefix["sha256"]
            or not 0 < prior["seconds"] < note["seconds"]
            or note["seconds"] < prior["seconds"] + note["prefix"]["seconds"]
        ):
            raise ValueError("Changed traversal, shared controls or original grouping")
    return dict(
        version="sign-controls-1",
        questions=pin,
        pilot=PILOT_PIN if study == "miss" else None,
        **{k: v for k, v in check.items() if k not in ("mixed", "version")},
        original_group=GROUP * WIDTH * len(m),
        retained=n * WIDTH * len(m),
        comparison=compare(mixed, ids, known),
        effect=effect(mixed, reference),
        mixed=mixed,
        readouts=t.stamp(combined),
        traversals=t.stamp(runs),
    )


def check(study, pin, picks, proof):
    doc = STUDIES[study].board(pin)
    receipt = t.m.checked(CHOICES[study], picks, t.LIMIT)
    review = t.m.checked(report(study), proof, t.LIMIT)
    tape, runs = receipt["readouts"], receipt["runs"]
    fresh = STUDIES[study].receipt(pin, doc, tape, runs)
    if p.encode(fresh) != CHOICES[study].read_bytes():
        raise ValueError("Changed decisions")
    built = bind(study, pin, doc, review["mixed"], tape, runs, history(doc))
    t.record(report(study), dict(built, choices=picks), True)
    return built["comparison"]
