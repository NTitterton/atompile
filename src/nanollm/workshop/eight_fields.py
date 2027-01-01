"""Two ordered traversals of each unique balanced wheel on three time grids."""

from __future__ import annotations

import gzip
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import eight_fields as rules
from atompile.fetch import digest

from . import brake_fields as f
from . import brake_transfer as fine
from . import brake_trials as first
from . import eight_drawings as base

e, d, score = rules.e, rules.d, rules.score
search = f.search
PHASES = ("measure", "repeat")
SIZE = {"coarse": 128, "fine": 24}
BLOCK = 450_000
CLI = Path("scripts/workshop/eight_fields.py")


def controls():
    plan = d.read(d.PLAN, e.settings()["sources"][str(d.PLAN)])
    doc = first.checked_control(plan["calibration"])
    data = d.read(d.archive(d.CONTROL), doc["archive"], packed=True)
    return {
        w: {k: score.receiver(f.unpack(v)).pack() for k, v in items.items()}
        for w, items in data.items()
    }


def prepare(mode, pin):
    answers, original = rules.votes.locked(pin)
    past, blocked = base.exclusions()
    plan = d.read(e.PLAN, answers["job"]["plan"])
    if (
        d.stamp(sorted(past)) != plan["excluded"]
        or d.stamp(sorted(blocked)) != plan["balance"]
        or e.verify(original, past, blocked) != plan["inventory"]
    ):
        raise ValueError("Historical exclusions or starting gears changed")
    layout, words = rules.layout(mode, answers, original, past, blocked)
    if rules.verify_layout(mode, answers, original, layout) != words:
        raise ValueError("Different stable wheel list")
    job = dict(
        mode=mode,
        protocol=e.PIN,
        plan=answers["job"]["plan"],
        choices=pin,
        source=rules.files(),
        wrapper=digest(Path(__file__)),
        drawing=digest(Path(base.__file__)),
        cli=digest(CLI),
        solver=f.source(),
        roster=d.stamp(layout),
        size=SIZE[mode],
    )
    return job, layout, words


def batches(mode, words):
    if not words or sorted(set(words)) != words:
        raise ValueError("Expected distinct drawings in order")
    group = SIZE[mode]
    return [words[i : i + group] for i in range(0, len(words), group)]


def folder(root, mode, phase, create=False):
    if mode not in SIZE or phase not in PHASES:
        raise ValueError("Invalid mode or phase")
    for path in (root, root / mode, root / mode / phase):
        if path.is_symlink() or path.exists() and not path.is_dir():
            raise ValueError("Invalid working directory")
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        elif not path.is_dir():
            raise ValueError("Absent traversal directory")
    return path


def filename(index):
    if type(index) is not int or not 0 <= index < 1000:
        raise ValueError("Invalid group index")
    return f"{index:03d}.json.gz"


def complete(root, mode, phase, parts):
    current = folder(root, mode, phase)
    if {f.name for f in current.iterdir()} != {filename(i) for i in range(len(parts))}:
        raise ValueError("Unknown or missing measurements")


def block(root, job, phase, index, words, compute=None):
    mode = job["mode"]
    path = folder(root, mode, phase) / filename(index)
    if path.is_symlink():
        raise ValueError("Unexpected trial link")
    header = dict(study=d.stamp(job), phase=phase, index=index, words=d.stamp(words))
    other = None if phase == "measure" else block(root, job, "measure", index, words)
    if not path.exists() and compute is not None:
        rows = compute(words)
        rules.decode(mode, rows, words)
        if other is not None and other != rows:
            raise ValueError("Different trace after reversing launches")
        payload = d.encode(dict(header=header, rows=rows, signature=d.stamp(rows)))
        if len(payload) > BLOCK:
            raise ValueError("Oversized launch block")
        search.src.write_once(path, gzip.compress(payload, compresslevel=3, mtime=0), False)
    if not path.is_file():
        raise ValueError("Missing batch")
    doc = d.read(path, digest(path), BLOCK, packed=True)
    rows = doc["rows"]
    if (
        doc != dict(header=header, rows=rows, signature=d.stamp(rows))
        or other is not None
        and other != rows
    ):
        raise ValueError("Different trial order or results")
    rules.decode(mode, rows, words)
    return rows


def evaluate(mode, words, table, workers, reverse):
    if (
        type(workers) is not int
        or not 1 <= workers <= 12
        or type(reverse) is not bool
        or not words
        or len(words) > SIZE[mode]
        or len(set(words)) != len(words)
    ):
        raise ValueError("Invalid trial request")
    if mode == "coarse":
        return {
            word: {"20fs": packed}
            for word, packed in first.evaluate(words, table, workers, reverse)
        }
    if mode != "fine" or (table.step, table.lag) != (1, 1):
        raise ValueError("Wrong fine field dimensions")
    ordered = words[::-1] if reverse else words
    params = {w: search.x.params(w, rebuild=True) for w in ordered}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {w: pool.submit(fine.evaluate, w, table, params[w], reverse) for w in ordered}
        return {w: futures[w].result() for w in words}


def validate_control(mode, rows, prior):
    if d.REFERENCE not in rows:
        raise ValueError("Missing uniform control")
    for word, record in rows.items():
        if word in prior and record != {k: prior[word][k] for k in rules.PANELS[mode]}:
            raise ValueError("Changed earlier measurements")


def field(mode, path):
    n = 2 if mode == "coarse" else 1
    return search.x.reduce_fields(f.fields(path), n, n)


def trial(mode, fields, workers):
    old = controls()
    words = sorted(old)
    table = field(mode, fields)
    ref = None
    for reverse in (False, True):
        out = evaluate(mode, words, table, workers, reverse)
        validate_control(mode, out, old)
        if ref is not None and ref != out:
            raise ValueError("Controls changed")
        ref = out
        result = rules.totals(mode, rules.decode(mode, out, words))
        print(mode, reverse, len(words), result["launches"], d.stamp(out), flush=True)


def measure(mode, phase, pin, root, fields, workers, reserve):
    job, _, words = prepare(mode, pin)
    if (
        root.resolve() == fields.resolve()
        or phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
    ):
        raise ValueError("Separate the field and run folders and supply the worker count")
    folder(root, mode, phase, True)
    parts = batches(mode, words)
    reverse = phase == "repeat"
    if reverse:
        complete(root, mode, "measure", parts)
    search.m.f.budget(root, reserve, BLOCK * len(parts))
    table = field(mode, fields)
    start = time.monotonic()

    def run(batch):
        search.m.f.budget(root, reserve, 2 * BLOCK)
        return evaluate(mode, batch, table, workers, reverse)

    for n, i in enumerate(range(len(parts))[:: -1 if reverse else 1], 1):
        block(root, job, phase, i, parts[i], run)
        print(
            mode,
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
    complete(root, mode, phase, parts)


def collect(root, job, words):
    mode = job["mode"]
    parts = batches(mode, words)
    for phase in PHASES:
        complete(root, mode, phase, parts)
    if {p.name for p in (root / mode).iterdir()} != set(PHASES):
        raise ValueError("Need two traversals")
    data = {}
    for i, part in enumerate(parts):
        data.update(block(root, job, "repeat", i, part))
    return data


def archive(mode, phase, pin, root, reserve):
    job, layout, words = prepare(mode, pin)
    target = rules.OUT[mode]
    tape = d.archive(target)
    new = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        f.is_symlink() or f.exists() == new for f in (target, tape)
    ):
        raise ValueError("Create a fresh archive or verify a complete one")
    if phase == "check":
        data = d.read(tape, d.read(target, digest(target))["archive"], rules.LIMIT, packed=True)
    else:
        data = collect(root, job, words)
    validate_control(mode, data, controls())
    stats = rules.totals(mode, rules.decode(mode, data, words))
    raw = d.encode(data)
    if len(raw) > rules.LIMIT:
        raise ValueError("Unexpected measurements volume")
    if new:
        search.m.f.budget(target.parent, reserve, 2 * rules.LIMIT)
        search.src.write_once(tape, gzip.compress(raw, compresslevel=6, mtime=0), False)
    sha = digest(tape)
    if d.read(tape, sha, rules.LIMIT, packed=True) != data:
        raise ValueError("Changed archive")
    report = dict(
        version="eight-fields-1",
        job=job,
        layout=layout,
        summary=stats,
        archive=sha,
        payload=d.stamp(data),
    )
    search.src.write_once(target, d.encode(report), not new)
    answers, original = rules.votes.locked(pin)
    rules.read(mode, digest(target), pin, answers, original)
    print(
        target,
        digest(target),
        stats["launches"],
        len(words),
        len(layout["invalid"]),
        len(layout["historical"]),
        flush=True,
    )
