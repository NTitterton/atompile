"""Measure a user's terminal designs once per orientation in each of two orders."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import submitted_rims as own
from atompile.fetch import digest

from . import reward_steps as run

d, e, f = own.d, own.e, own.f
CLI = Path("scripts/workshop/score_rims.py")
PHASES = run.PHASES
LIMIT = 2_000_000


def submit(root, files, simultaneous, reserve):
    if root.is_symlink() or root.exists():
        raise ValueError("Choose an unused output directory")
    entry = own.submit(files, simultaneous)
    root.parent.mkdir(parents=True, exist_ok=True)
    run.search.m.f.budget(root.parent, reserve, d.LIMIT)
    root.mkdir(mode=0o700)
    file = root / own.CARD
    run.search.src.write_once(file, d.encode(entry), False)
    pin = digest(file)
    if own.locked(root, pin) != entry:
        raise ValueError("Different answer after export")
    print(file, pin, "terminal drawings", len(set(entry["frames"][-1])), flush=True)


def prepare(root, pin, reference):
    entry = own.locked(root, pin)
    reference_doc = d.read(e.FINE, reference)
    pick = reference_doc["job"]["choices"]
    votes, start = f.votes.locked(pick)
    if start != entry["frames"][0] or votes["job"]["plan"] != own.PLAN:
        raise ValueError("Different challenge")
    report, earlier = f.read("fine", reference, pick, votes, start)
    past, blocked = run.history.exclusions()
    control = d.read(e.PLAN, own.PLAN)
    if (
        d.stamp(sorted(past)) != control["excluded"]
        or d.stamp(sorted(blocked)) != control["balance"]
        or report["job"]["solver"] != run.runner.f.source()
    ):
        raise ValueError("Changed balance, earlier inventory or solver")
    plan = own.allocation(entry["frames"][-1], blocked, earlier)
    stamp = dict(
        submission=pin,
        reference=reference,
        choices=pick,
        plan=d.stamp(plan),
        solver=run.runner.header(pin),
        script=digest(CLI),
        sources={
            m.__name__: digest(Path(m.__file__)) for m in (own, own.g, run, run.history, run.fine)
        },
        runner=digest(Path(__file__)),
    )
    context = (entry, votes["frames"], report["layout"], earlier, past, blocked)
    return plan, stamp, context


def measure(root, phase, prepared, fields, workers, limit, reserve):
    plan, stamp, _ = prepared
    if phase not in PHASES:
        raise ValueError("Expected measure or repeat")
    if not plan["queue"]:
        if (root / "motion").exists() or (root / "motion").is_symlink():
            raise ValueError("Unexpected motion for a stored set")
        print("Every eligible design is already in the archive")
        return
    run.measure(phase, plan["queue"], stamp, root / "motion", fields, workers, reserve, limit=limit)


def collect(root, phase, prepared, reserve, posted=None):
    plan, stamp, context = prepared
    tape = root / own.EXTRA
    report = root / own.SCORES
    fresh = phase == "record"
    if (
        phase not in ("record", "verify", "check")
        or (phase == "check") != (posted is not None)
        or any(file.is_symlink() or file.exists() == fresh for file in (tape, report))
    ):
        raise ValueError("Record once before verifying or checking")
    if phase == "check":
        published = d.read(report, posted)
        new = d.read(tape, published["archive"], LIMIT, packed=True)
    elif plan["queue"]:
        new = run.fine.collect(root / "motion", plan["queue"], stamp)
    else:
        if (root / "motion").exists() or (root / "motion").is_symlink():
            raise ValueError("Unexpected measurements")
        new = {}
    entry, frames, layout, existing, past, blocked = context
    stats = own.evaluate(entry, frames, layout, existing, new, past, blocked)
    payload = d.encode(new)
    if len(payload) > LIMIT or stats["plan"] != plan:
        raise ValueError("Unregistered or excessive launches")
    if fresh:
        run.search.m.f.budget(root, reserve, d.LIMIT + LIMIT)
        run.search.src.write_once(tape, gzip.compress(payload, compresslevel=6, mtime=0), False)
    archive = digest(tape)
    if not fresh:
        previous = d.read(report, posted or digest(report))
        if archive != previous["archive"]:
            raise ValueError("Compressed measurement digest changed")
    if d.read(tape, archive, LIMIT, packed=True) != new:
        raise ValueError("Recorded and measured launches differ")
    body = dict(**stats, archive=archive, job=stamp, repeated=plan["each_order"])
    run.search.src.write_once(report, d.encode(body), not fresh)
    receipt = digest(report)
    if (posted is not None and receipt != posted) or d.read(report, receipt) != body:
        raise ValueError("Different score report")
    print(report, receipt, flush=True)
    print(stats["summary"], flush=True)
    for name, match in stats["comparisons"].items():
        print(name, match["gap"], match["limits"], match["wins"], match["ties"], match["losses"])
    return body
