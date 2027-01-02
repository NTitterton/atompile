"""Validate a complete Eight Moves submission and score previously unseen terminal wheels."""

from __future__ import annotations

import hashlib
from pathlib import Path

from . import eight_results as g
from .fetch import digest
from .practice import parse

e, d, f = g.e, g.d, g.f
VERSION = "submitted-rims-1"
PLAN = "09f32de2b39c577c28a35f71fc387b677452b10e1cfa6c6ccd46b43bf2ba6051"
BATCH_BYTES = 1_000_000
CARD = "entry.json"
SCORES = "results.json"
EXTRA = "measurements.json.gz"


def key(index, turn, word):
    d.holes(word)
    tag = hashlib.sha256(word.encode("ascii")).hexdigest()[:16]
    return f"eight-{index:03d}-{turn + 1}-{tag}"


def prompts(start, wheels, turn, simultaneous):
    if type(simultaneous) is not bool:
        raise ValueError("Use the same mode for the entire submission")
    draws = e.queries(start, wheels, turn, "simultaneous" if simultaneous else "league")
    return [key(j, turn, q) for j, q in enumerate(draws)]


def replies(data, ids):
    """Match on the exact question ID. Refuse missing, stale and duplicate answers."""
    if (
        len(ids) != e.N
        or len(set(ids)) != e.N
        or type(data) is not bytes
        or len(data) > BATCH_BYTES
        or len(data.splitlines()) != e.N
    ):
        raise ValueError("Need 120 single-line answers per round")
    remaining = set(ids)
    result = {}
    for i, line in enumerate(data.splitlines(), 1):
        try:
            item = parse(line.decode("utf8")) if 1 <= len(line) <= 4096 else None
            if (
                type(item) is not dict
                or set(item) != {"id", "answer"}
                or type(item["id"]) is not str
                or item["id"] not in remaining
                or type(item["answer"]) is not str
                or item["answer"] not in d.ACTIONS
            ):
                raise ValueError
            remaining.remove(item["id"])
            result[item["id"]] = item["answer"]
        except (ValueError, RecursionError) as err:
            raise ValueError(f"Bad question ID or two-digit answer on line {i}") from err
    return [result[k] for k in ids]


def entry(start, turns, simultaneous, *, decode=False):
    if len(turns) != e.MOVES or len(start) != e.N or type(simultaneous) is not bool:
        raise ValueError("Supply eight complete rounds and one mode")
    actions = []
    questions = []
    frames = [start]
    for turn, source in enumerate(turns):
        ids = prompts(start, frames[-1], turn, simultaneous)
        questions.append(d.stamp(ids))
        steps = replies(source, ids) if decode else source
        if (
            type(steps) is not list
            or len(steps) != e.N
            or any(type(x) is not str or x not in d.ACTIONS for x in steps)
        ):
            raise ValueError("Expected 120 valid actions each round")
        actions.append(steps)
        frames.append(e.apply(frames[-1], turn, steps))
    return dict(
        version=VERSION,
        source=digest(Path(__file__)),
        plan=PLAN,
        protocol=e.PIN,
        simultaneous=simultaneous,
        questions=questions,
        actions=actions,
        frames=frames,
    )


def submit(files, simultaneous):
    if len(files) != e.MOVES:
        raise ValueError("Provide all eight answer files in order")
    data = []
    for file in files:
        if file.is_symlink() or not file.is_file() or file.stat().st_size > BATCH_BYTES:
            raise ValueError("Missing, linked or oversized answer file")
        with file.open("rb") as stream:
            data.append(stream.read(BATCH_BYTES + 1))
    return entry(e.locked(PLAN), data, simultaneous, decode=True)


def locked(root, pin):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected the folder containing the original submission")
    info = d.read(root / CARD, pin)
    expected = entry(e.locked(PLAN), info["actions"], info["simultaneous"])
    if d.encode(info) != d.encode(expected):
        raise ValueError("Changed submission or starting schedule")
    return info


def allocation(frame, blocked, recorded):
    """Reusing a measurement requires the same oriented wheel."""
    if len(frame) != e.N or d.REFERENCE not in recorded or d.s.number(d.REFERENCE) in blocked:
        raise ValueError("Missing control or incomplete drawing set")
    words = sorted(set(frame))
    bad = [w for w in words if d.s.number(w) in blocked]
    valid = set(words) - set(bad)
    known = sorted(valid & set(recorded))
    novel = sorted(valid - set(recorded))
    if set(bad) & set(recorded):
        raise ValueError("Recorded motion on a disallowed drawing")
    todo = [d.REFERENCE, *novel] if novel else []
    return dict(
        distinct=len(words),
        invalid=bad,
        known=known,
        new=novel,
        queue=todo,
        new_launches=len(novel) * 1280,
        control_launches=1280 if novel else 0,
        each_order=len(todo) * 1280,
    )


def combine(plan, existing, extra):
    fresh = f.decode("fine", extra, plan["queue"])
    if fresh:
        reference = {k: r.pack() for k, r in existing[d.REFERENCE].items()}
        if extra[d.REFERENCE] != reference or set(fresh) & set(existing) != {d.REFERENCE}:
            raise ValueError("Changed control or repeated old trial")
    return {**existing, **fresh}


def compare(frame, other, values, rows, denied, picks):
    x, y = ([g.strengths("fine", w, values, denied) for w in v] for v in (frame, other))
    summary = g.distribution(x, y, picks)
    work = g.shared(frame, other, rows, denied)
    if summary["credit"] != work["work_effect"] + work["coverage_effect"]:
        raise ValueError("Mismatched work and coverage")
    return dict(
        **summary, identical=sum(a == b for a, b in zip(frame, other, strict=True)), starts=work
    )


def evaluate(own, public, layout, original, extra, past, blocked):
    frames = own["frames"]
    final = frames[-1]
    plan = allocation(final, blocked, original)
    rows = combine(plan, original, extra)
    if any(d.s.number(w) not in blocked for w in layout["invalid"]):
        raise ValueError("Original eligibility changed")
    denied = set(layout["invalid"]) | set(plan["invalid"])
    previous = {w for w in set(final) if e.cycle(w) in past}
    values = g.measure("fine", rows)
    record = g.frames(final, denied, previous, values, "fine", frames[0], frames[-2])
    references = {e.INPUT: frames[0], **{player: public[player][-1] for player in e.PLAYERS}}
    picks = g.sample()
    scores = {
        k: compare(final, peer, values, rows, denied, picks) for k, peer in references.items()
    }
    results = [
        dict(index=i, wheel=w, eligible=w not in denied, **g.strengths("fine", w, values, denied))
        for i, w in enumerate(final)
    ]
    return dict(
        version=VERSION,
        summary=record,
        questions=results,
        comparisons=scores,
        nomination=g.nominate(final, values, denied),
        plan=plan,
        raw=d.stamp(extra),
    )
