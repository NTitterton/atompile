"""Repeat the frozen repair paths on the finer grid and through direct integrations."""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import repair_checks as assess
from atompile.fetch import digest

from . import neighbor_contacts as direct
from . import neighbor_steps as fine
from . import repair_rounds as grade

t, x = grade.t, assess.x
m = direct.m
s, encode = t.search, t.encode
STEPS = Path("reports/three-repairs-steps.json")
FORCES = Path("reports/three-repairs-direct.json")
LIMIT = 4_000_000
FIRST = "1300302023201233"
MAX = x.N * (1 + len(x.POLICIES) * len(x.ROUNDS))


def raw(out):
    return out.with_name(out.name + ".gz")


def study(pin, short):
    original, state = grade.recorded(pin)
    panel = grade.cases(state, direct=short)
    names = sorted(panel[2])
    if (
        panel[0][0] != FIRST
        or original["study"] != x.PIN
        or not 2 <= len(names) <= 1 + len(x.REPLAY) * len(x.ROUNDS)
        and short
        or not x.N * 2 <= len(names) <= MAX
        and not short
    ):
        raise ValueError("Unexpected initial word or size of replay")
    return panel, dict(
        study=x.PIN,
        score=pin,
        plan=original["plan"],
        names=names,
        driver=digest(Path(__file__)),
        grading=digest(Path(assess.__file__)),
        sources={
            z.__name__: digest(Path(z.__file__))
            for z in (
                grade,
                assess.score,
                x,
                assess.direct,
                direct,
                fine,
                fine.previous,
                assess.direct.motion,
            )
        },
    )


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
        dict(**stamp, version="three-repairs-steps-1", reference=s.header()),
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
        "version": "three-repairs-direct-1",
        "drawings": {w: m.p.assembly(w)[1] for w in names},
    }


def tasks(names, reverse):
    if names != sorted(set(names)) or not 2 <= len(names) <= 10 or type(reverse) is not bool:
        raise ValueError("Invalid list of direct integrations")
    keys = [
        (p, j, w) for j in range(assess.direct.old.POSITIONS) for w in names for p in assess.PHASES
    ]
    if len(keys) != 32 * len(names) or set(keys) != set(assess.direct.old.cases(names)):
        raise ValueError("Unexpected integration schedule")
    return keys[::-1] if reverse else keys


def require(root, phase, workers):
    if (
        root.is_symlink()
        or any((root / k).is_symlink() for k in x.g.PHASES)
        or phase not in x.g.PHASES
        or type(workers) is not int
        or not 1 <= workers <= 10
    ):
        raise ValueError("Invalid folder or launch settings")
    return phase == "repeat"


def directory(root, phase, reserve):
    folder = root / phase
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    m.f.budget(root, reserve, 80_000_000)
    return folder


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


def destination(out, phase):
    if phase not in ("record", "verify", "check"):
        raise ValueError("Record, verify or regrade only")
    new = phase == "record"
    if any(p.is_symlink() or p.exists() == new for p in (out, raw(out))):
        raise ValueError("Use fresh report paths when recording")
    return new


def save(out, result, recording):
    doc = dict(**result, archive=t.pin(raw(out)))
    s.src.write_once(out, encode(doc), not recording)
    print(out, t.pin(out), doc["recorded"], doc["repeated"], flush=True)
    return doc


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
