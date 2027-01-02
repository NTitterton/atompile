"""Measure each accepted drawing at 20 fs only after committing the answer set."""

from __future__ import annotations

import gzip
import time
from pathlib import Path

from atompile import shuffled_scores as scoring
from atompile.fetch import digest

from . import eight_fields as engine
from . import shuffled_cuts as inputs

d, s, mode = scoring.d, scoring.s, scoring.MODE
search = engine.search
PHASES = engine.PHASES
CLI = Path("scripts/workshop/shuffled_gears.py")


def prepare(pin):
    answers = scoring.voting.locked(pin)
    inputs.draw(True, 0)
    forms = s.fresh(answers["plan"])
    words = scoring.roster(forms)
    original = d.read(d.PLAN, s.settings()["sources"][str(d.PLAN)])
    solver = engine.f.source()
    if solver != d.read(d.CONTROL, original["calibration"])["code"]:
        raise ValueError("Changed motion calculation")
    job = dict(
        mode=mode,
        protocol=s.PIN,
        plan=answers["plan"],
        choices=pin,
        source=scoring.source(),
        wrapper=digest(Path(__file__)),
        runner=digest(Path(engine.__file__)),
        cli=digest(CLI),
        solver=solver,
        batch=digest(Path(engine.first.__file__)),
        roster=d.stamp(words),
        size=engine.SIZE[mode],
    )
    return job, words, forms, answers


def measure(phase, pin, root, fields, workers, reserve):
    job, words, _, _ = prepare(pin)
    if (
        root.resolve() == fields.resolve()
        or phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
    ):
        raise ValueError("Require a valid traversal, worker count and separate folders")
    engine.folder(root, mode, phase, True)
    parts = engine.batches(mode, words)
    reverse = phase == "repeat"
    if reverse:
        engine.complete(root, mode, "measure", parts)
    search.m.f.budget(root, reserve, engine.BLOCK * len(parts))
    table = engine.field(mode, fields)
    start = time.monotonic()

    def run(batch):
        search.m.f.budget(root, reserve, 2 * engine.BLOCK)
        return engine.evaluate(mode, batch, table, workers, reverse)

    for n, i in enumerate(range(len(parts))[:: -1 if reverse else 1], 1):
        engine.block(root, job, phase, i, parts[i], run)
        print(
            phase,
            n,
            "of",
            len(parts),
            "batches",
            len(words),
            "wheels",
            round(time.monotonic() - start, 2),
            "seconds",
            flush=True,
        )
    engine.complete(root, mode, phase, parts)


def archive(phase, pin, root, reserve):
    job, words, forms, answers = prepare(pin)
    target = s.GEARS
    tape = s.HISTORY
    new = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        p.is_symlink() or p.exists() == new for p in (target, tape)
    ):
        raise ValueError("Record on fresh paths or verify published measurements")
    if phase == "check":
        data = d.read(tape, d.read(target, digest(target))["archive"], scoring.LIM, packed=True)
    else:
        data = engine.collect(root, job, words)
    engine.validate_control(mode, data, engine.controls())
    stats, _ = scoring.panel(data, forms)
    raw = d.encode(data)
    if len(raw) > scoring.LIM:
        raise ValueError("Oversized panel")
    if new:
        search.m.f.budget(target.parent, reserve, 2 * scoring.LIM)
        search.src.write_once(tape, gzip.compress(raw, compresslevel=6, mtime=0), False)
    report = dict(
        version=scoring.FIELD, job=job, summary=stats, archive=digest(tape), payload=d.stamp(data)
    )
    search.src.write_once(target, d.encode(report), not new)
    scoring.read(digest(target), pin, answers)
    print(target, digest(target), report["archive"], stats["launches"], stats["robust"], flush=True)
