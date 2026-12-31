"""Replay only registered protected repairs, without changing a single submitted edit."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import protected_checks as assess
from atompile.fetch import digest

from . import protected_players as play
from . import repair_checks as earlier

direct, fine = earlier.direct, earlier.fine
t, x = earlier.t, assess.x
m = direct.m
s, encode = t.search, t.encode
STEPS = Path("reports/protected-steps.json")
FORCES = Path("reports/protected-direct.json")
LIMIT = 6_000_000
FIRST = ["1032101131332213", "0123212112012302"]
MAX = x.N * (1 + len(x.RECHECK))
raw = earlier.raw
require = earlier.require
tasks = earlier.tasks
directory = earlier.directory
destination = earlier.destination
save = earlier.save


def study(pin, short):
    if not pin:
        raise ValueError("Require the verified screen")
    t.pin(x.REPORT, pin)
    original = s.load(x.REPORT)
    if (
        original["version"] != "protected-starts-1"
        or original["study"] != x.PIN
        or original["alternatives_report"] != digest(x.ALTS)
        or original["training"] != digest(x.DEV)
        or original["scorer"] != digest(Path(assess.grade.__file__))
    ):
        raise ValueError("Changed protected screen")
    plan, before, ballot = play.checked(
        original["plan"], original["observed"], original["fit"], original["picks"]
    )
    panel, _, options = play.trials.archive(
        "alternatives", original["plan"], original["picks"], "check"
    )
    if plan != panel or plan["drafts"][:2] != FIRST:
        raise ValueError("Unexpected panel or direct subset")
    cases = assess.roster(plan, ballot, before, options, short)
    names = sorted(cases[1])
    n = len(x.DIRECT) if short else x.N
    if not 2 * n <= len(names) <= n * (1 + len(x.RECHECK)):
        raise ValueError("Changed number of trial words")
    if not short:
        records = assess.evaluate(*cases)
        for k, scores in records.items():
            if assess.grade.summary(scores) != original["methods"]["observed"][k]:
                raise ValueError("Mismatched screen decisions")
    return cases, dict(
        study=x.PIN,
        score=pin,
        plan=original["plan"],
        picks=original["picks"],
        names=names,
        driver=digest(Path(__file__)),
        grading=digest(Path(assess.__file__)),
        sources=play.a.modules(
            assess.grade,
            assess.prior,
            play,
            x,
            earlier,
            assess.direct,
            direct,
            fine,
            fine.previous,
            assess.direct.motion,
        ),
    )


def compact(stamp):
    """Keep a fingerprint of the full roster in the individual panel headers."""
    return {**stamp, "names": x.g.stamp(stamp["names"])}


def steps(pin):
    cases, stamp = study(pin, False)
    cfg, controls = s.inputs()
    if (
        cfg["grids"][2:] != [[1, 1], [1, 1]]
        or cfg["intervals_fs"][2:] != [5, 1.25]
        or s.paired.INTERVAL != 0.00125
        or fine.io.settings()["fields"] != cfg["fields"]
    ):
        raise ValueError("Changed field or timestep")
    return (
        cases,
        dict(**stamp, version="protected-steps-1", reference=s.header()),
        s.controls(controls),
    )


def summary(candidates):
    if candidates != sorted(set(candidates)) or not x.N * 2 <= len(candidates) <= MAX:
        raise ValueError("Use all the unique submitted drawings")
    return {
        f"panel-{i // fine.WIDTH:03d}.json": candidates[i : i + fine.WIDTH]
        for i in range(0, len(candidates), fine.WIDTH)
    }


def forces(pin, run):
    cases, info = study(pin, True)
    _, base = m.identity(run)
    names = info["names"]
    if set(names) & set(base["names"]) or set(names) & set(s.load(s.OUT)["drawings"]):
        raise ValueError("Expected previously unmeasured paths")
    return cases, {
        **base,
        **info,
        "version": "protected-direct-1",
        "drawings": {w: m.p.assembly(w)[1] for w in names},
    }


def measure_forces(root, phase, workers, pin, reserve):
    reverse = require(root, phase, workers)
    _, stamp = forces(pin, True)
    jobs = tasks(stamp["names"], reverse)
    if reverse:
        m.inventory(root, m.PHASES[0], stamp)
    directory(root, phase, reserve)

    def compute(key):
        return m.visit(root, phase, key, stamp, reserve)

    count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, n in enumerate(pool.map(compute, jobs), 1):
            count += n
            if j % 4 == 0:
                print(phase, j, "of", len(jobs), "groups", count, "steps", flush=True)
    m.inventory(root, phase, stamp)


def measure_fields(root, phase, workers, pin, reserve, fields):
    reverse = require(root, phase, workers)
    if (
        fields.is_symlink()
        or root.resolve().is_relative_to(fields.resolve())
        or fields.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Separate the field cache")
    _, stamp, known = steps(pin)
    panels = summary(stamp["names"])
    stamp = compact(stamp)
    if reverse and {p.name for p in (root / "measure").iterdir()} != set(panels):
        raise ValueError("Incomplete first measurements")
    top = directory(root, phase, reserve)
    s.sim.native()
    s.x.reference()
    full = s.x.reduce_fields(s.src.load(stamp["reference"]["fields"], fields), 1, 1)
    for i, label in enumerate(reversed(panels) if reverse else panels, 1):
        words = panels[label]
        m.f.budget(root, reserve, 6_000_000)
        if not (top / label).exists():
            rows = fine.compute(words, full, known, workers, reverse)
            fine.assess.read(rows, words)
            if reverse and rows != fine.load(root / "measure", label, stamp, words):
                raise ValueError("Second pass changed the outcomes")
            s.src.write_once(top / label, encode(dict(header=stamp, masks=rows)), False)
        saved = fine.load(top, label, stamp, words)
        if reverse and saved != fine.load(root / "measure", label, stamp, words):
            raise ValueError("Changed saved launches")
        print(phase, i, "of", len(panels), label, len(words), flush=True)


def collect_fields(root, stamp):
    inventory = summary(stamp["names"])
    stamp = compact(stamp)
    if (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != set(x.g.PHASES)
        or any(
            (root / p).is_symlink() or {q.name for q in (root / p).iterdir()} != set(inventory)
            for p in x.g.PHASES
        )
    ):
        raise ValueError("Require both passes over all panels")
    data = []
    for name, words in inventory.items():
        a, b = [fine.load(root / phase, name, stamp, words) for phase in x.g.PHASES]
        if a != b:
            raise ValueError("Different refinement records")
        data.extend(a)
    return data


def archive_fields(phase, root, pin, reserve):
    record = destination(STEPS, phase)
    cases, stamp, known = steps(pin)
    tape = raw(STEPS)
    rows = s.raw(tape, LIMIT) if phase == "check" else collect_fields(root, stamp)
    fine.validate_controls(known, rows)
    obs = fine.assess.read(rows, stamp["names"])
    panels = assess.predicted(obs, stamp["names"])
    result = assess.compare(cases, panels)
    if record:
        content = encode(rows)
        if len(content) > LIMIT:
            raise ValueError("Oversized trial records")
        m.f.budget(tape.parent, reserve, LIMIT * 2)
        s.src.write_once(tape, gzip.compress(content, mtime=0), False)
    if rows != s.raw(tape, LIMIT):
        raise ValueError("Unexpected archive contents")
    total = len(obs) * x.s.N * 2
    return save(
        STEPS,
        dict(**stamp, **result, recorded=total, repeated=total, payload=x.g.stamp(rows)),
        record,
    ), obs


def estimates(stamp, refined):
    if not refined:
        raise ValueError("Use the published refinement digest")
    t.pin(STEPS, refined)
    _, all_rows = archive_fields("check", None, stamp["score"], None)
    return {w: all_rows[w] for w in stamp["names"]}


def archive_forces(phase, root, pin, reserve, refined):
    record = destination(FORCES, phase)
    cases, stamp = forces(pin, False)
    tape = raw(FORCES)
    known = estimates(stamp, refined)
    if phase != "check" and (
        root.is_symlink()
        or {p.name for p in root.iterdir()} != set(m.PHASES)
        or any((root / p).is_symlink() for p in m.PHASES)
    ):
        raise ValueError("Need both independent contact passes")
    rows = m.common.read(tape, m.common.LIMIT) if phase == "check" else m.collect(root, stamp)
    info = m.validate(stamp, rows)
    if (
        info["names"] != sorted(info["drawings"])
        or info["repeated"] != info["recorded"]
        or info["recorded"] != len(info["names"]) * 256
    ):
        raise ValueError("Incomplete or inconsistent direct replay")
    tables = assess.direct.motion.matrix(stamp["drawings"], m.f.settings(), rows)
    stats = assess.measured(cases, tables, known)
    if record:
        m.f.budget(tape.parent, reserve, 40_000_000)
        m.common.save(tape, rows, m.common.LIMIT)
    if phase != "check" and encode(m.common.read(tape, m.common.LIMIT)) != encode(rows):
        raise ValueError("Inconsistent direct records")
    return save(FORCES, dict(**info, **stats, refinement=refined), record)
