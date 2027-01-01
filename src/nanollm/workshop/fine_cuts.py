"""Two reversed traversals at both fine settings for the preregistered policy slate."""

from __future__ import annotations

import gzip
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import fine_cuts as f
from atompile.fetch import digest

from . import brake_transfer as runner

d, search = f.d, runner.search
PHASES = runner.PHASES
CLI = Path("scripts/workshop/fine_cuts.py")


def source(selection):
    return dict(
        choices=selection,
        protocol=f.PIN,
        source=runner.header(selection),
        study=digest(Path(f.__file__)),
        runner=digest(Path(__file__)),
        tool=digest(CLI),
    )


def select(tasks, votes, verify, reserve):
    doc = f.selection(tasks, votes)
    search.m.f.budget(f.CHOICES.parent, reserve, d.LIMIT)
    search.src.write_once(f.CHOICES, d.encode(doc), verify)
    pin = digest(f.CHOICES)
    if f.locked(pin) != doc:
        raise ValueError("Slate changed")
    print(f.CHOICES, pin, len(doc["drawings"]), len(doc["measure"]) - 1, flush=True)


def pair(root, phase, w, stamp, generate):
    """Never replace a measurement on restart. The control is also checked against history."""
    path = runner.path(root, phase, w)
    previous = runner.read(root, "measure", w, stamp) if phase == "repeat" else None
    if not path.exists():
        rows = generate(w)
        if previous is not None and previous != rows:
            raise ValueError("Different fine launches under reversal")
        entry = dict(word=w, study=stamp, phase=phase, rows=rows, stamp=d.stamp(rows))
        search.src.write_once(path, d.encode(entry), False)
    observed = runner.read(root, phase, w, stamp)
    if previous is not None and previous != observed:
        raise ValueError("Different saved fine launches")
    return w


def run(phase, pin, root, fields, workers, reserve):
    if (
        phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
        or root.resolve() == fields.resolve()
        or root.is_symlink()
        or (root / phase).is_symlink()
    ):
        raise ValueError("Invalid fine field request")
    layout = f.locked(pin)
    reverse = phase == "repeat"
    words = layout["measure"]
    if words[0] != d.REFERENCE:
        raise ValueError("Missing legacy control")
    if reverse:
        runner.inventory(root, "measure", words)
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, reserve, 4 * f.MAX)
    stamp = source(pin)
    grid = search.x.reduce_fields(runner.f.fields(fields), 1, 1)
    params = {}

    def generate(w):
        return runner.evaluate(w, grid, params[w], reverse)

    def launch(w):
        return pair(root, phase, w, stamp, generate)

    def submit(pool, w):
        if not runner.path(root, phase, w).exists():
            params[w] = search.x.params(w, rebuild=True)
        return pool.submit(launch, w)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if not reverse:
            submit(pool, d.REFERENCE).result()
        choices = words[1:][::-1] if reverse else words[1:]
        # Bound outstanding jobs. Build the atoms on the caller thread.
        for first in range(0, len(choices), 2 * workers):
            batch = choices[first : first + 2 * workers]
            futures = [submit(pool, w) for w in batch]
            for task in futures:
                task.result()
            params.clear()
            print(
                phase,
                first + len(batch),
                "of",
                len(choices),
                "wheels",
                round(time.perf_counter() - start, 2),
                "seconds",
                flush=True,
            )
        if reverse:
            submit(pool, d.REFERENCE).result()
    runner.inventory(root, phase, words)


def collect(root, words, stamp):
    if root.is_symlink() or {k.name for k in root.iterdir()} != set(PHASES):
        raise ValueError("Missing traversal")
    for mode in PHASES:
        runner.inventory(root, mode, words)
    data = {}
    for w in words:
        rows = runner.read(root, "measure", w, stamp)
        if rows != runner.read(root, "repeat", w, stamp):
            raise ValueError("Different results in repeated sequence")
        data[w] = rows
    return data


def archive(phase, pin, test, root, reserve, expected):
    fresh = phase == "record"
    if phase not in ("record", "verify", "check") or any(
        v.is_symlink() or v.exists() == fresh for v in (f.RESULT, f.TAPE)
    ):
        raise ValueError("Need a fresh pair of output paths or two existing files")
    plan = f.locked(pin, deep=True)
    stamp = source(pin)
    if phase == "check":
        old = d.read(f.RESULT, expected)
        data = d.read(f.TAPE, old["archive"], f.MAX, packed=True)
    else:
        data = collect(root, plan["measure"], stamp)
    runner.control(d.REFERENCE, data[d.REFERENCE])
    report = f.evaluate(plan, test, data)
    raw = d.encode(data)
    if len(raw) > f.MAX:
        raise ValueError("Oversized fine results")
    if fresh:
        search.m.f.budget(f.RESULT.parent, reserve, 2 * f.MAX)
        search.src.write_once(f.TAPE, gzip.compress(raw, compresslevel=6, mtime=0), False)
    sha = digest(f.TAPE)
    if d.read(f.TAPE, sha, f.MAX, packed=True) != data:
        raise ValueError("Reordered or different measurements")
    record = dict(
        version="fine-cuts-1", **stamp, **report, test=test, repeats=report["launches"], archive=sha
    )
    search.src.write_once(f.RESULT, d.encode(record), not fresh)
    pin_result = digest(f.RESULT)
    d.read(f.RESULT, pin_result)
    if phase == "check" and pin_result != expected:
        raise ValueError("Different sensitivity report")
    print(f.RESULT, pin_result, report["unique"], report["primary"], report["change"])
