"""Measure the paired rewards on the original meshes with the fine contact field."""

from __future__ import annotations

import gzip
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import reward_steps as study
from atompile.fetch import digest

from . import eight_drawings as history
from . import fine_cuts as fine

d, runner, search = study.d, fine.runner, fine.search
PHASES = runner.PHASES
CLI = Path("scripts/workshop/reward_steps.py")


def source(pin):
    return dict(
        practice=pin,
        protocol=study.PIN,
        source=runner.header(pin),
        study=digest(Path(study.__file__)),
        runner=digest(Path(__file__)),
        scheduler=digest(Path(fine.__file__)),
        cli=digest(CLI),
    )


def prepare(vote, confirm, reserve):
    if vote is None:
        file = study.PRACTICE
        doc, _ = study.practice()
    else:
        file = study.QUESTIONS
        doc = study.unseen(vote, *history.exclusions())
    search.m.f.budget(file.parent, reserve, d.LIMIT)
    search.src.write_once(file, d.encode(doc), confirm)
    pin = digest(file)
    if vote is None:
        study.locked(pin)
    else:
        study.fresh(pin)
    print(file, pin, len(doc["drawings"]), doc["words"], flush=True)


def calibration(fields, workers):
    cfg = study.settings()
    plan = d.read(d.PLAN, cfg["sources"][str(d.PLAN)])
    doc = d.read(d.CONTROL, plan["calibration"])
    old = d.read(d.archive(d.CONTROL), doc["archive"], packed=True)
    names = sorted(old)
    if (
        len(names) != 6
        or d.REFERENCE not in names
        or type(workers) is not int
        or not 1 <= workers <= 12
    ):
        raise ValueError("Need the six original control gears")
    table = search.x.reduce_fields(runner.f.fields(fields), 1, 1)
    parameters = {w: search.x.params(w, rebuild=True) for w in names}

    def check(w):
        expected = {
            dt: study.score.receiver(runner.f.unpack(old[w][dt])).pack() for dt in study.STEPS
        }
        for rev in (False, True):
            if runner.evaluate(w, table, parameters[w], rev) != expected:
                raise ValueError("The historical field scores changed")
        return w

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if list(pool.map(check, names)) != names:
            raise ValueError("Missing controls")
    print("controls", len(names), len(names) * 1280, "launches in each order", flush=True)


def measure(phase, words, stamp, root, fields, workers, reserve, *, limit=0):
    """Enqueue a limited number of gears. Keep geometry setup on the main thread."""
    if (
        phase not in PHASES
        or type(workers) is not int
        or not 1 <= workers <= 12
        or root.is_symlink()
        or (root / phase).is_symlink()
        or root.resolve() == fields.resolve()
        or not words
        or words[0] != d.REFERENCE
        or len(set(words)) != len(words)
        or type(limit) is not int
        or not 0 <= limit <= len(words)
    ):
        raise ValueError("Invalid measurement request")
    reverse = phase == "repeat"
    if reverse:
        runner.inventory(root, "measure", words)
    (root / phase).mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, reserve, 4 * study.MAX)
    table = search.x.reduce_fields(runner.f.fields(fields), 1, 1)
    start = time.monotonic()
    pending = deque()

    def issue(pool, w):
        params = None if runner.path(root, phase, w).exists() else search.x.params(w, rebuild=True)

        def integrate(name):
            if name != w or params is None:
                raise ValueError("Unexpected pending geometry")
            return runner.evaluate(w, table, params, reverse)

        pending.append((w, pool.submit(fine.pair, root, phase, w, stamp, integrate)))
        return params is not None

    def retrieve():
        name, future = pending.popleft()
        if future.result() != name:
            raise ValueError("Changed wheel")

    completed = added = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for w in words[::-1] if reverse else words:
            added += int(issue(pool, w))
            if w == d.REFERENCE or len(pending) >= 2 * workers:
                retrieve()
                completed += 1
                if not completed % 24:
                    search.m.f.budget(root, reserve, study.MAX)
                    print(
                        phase,
                        completed,
                        "of",
                        len(words),
                        "wheels",
                        added,
                        "new or pending",
                        round(time.monotonic() - start, 2),
                        "seconds",
                        flush=True,
                    )
            if limit and added >= limit:
                break
        while pending:
            retrieve()
            completed += 1
    if not limit or completed == len(words):
        runner.inventory(root, phase, words)
    print(
        phase,
        completed,
        "of",
        len(words),
        "wheels",
        added,
        "new",
        round(time.monotonic() - start, 2),
        "seconds",
        flush=True,
    )


def launch(phase, pin, root, fields, workers, reserve, limit=0):
    practice, _ = study.locked(pin)
    words = [d.REFERENCE, *study.words(practice["drawings"], study.N)]
    measure(phase, words, source(pin), root, fields, workers, reserve, limit=limit)


def pack(phase, pin, root, reserve, expected=None):
    fresh = phase == "record"
    if (
        phase not in ("record", "verify", "check")
        or (phase == "check") != (expected is not None)
        or any(f.is_symlink() or f.exists() == fresh for f in (study.RESULT, study.TAPE))
    ):
        raise ValueError("Supply new paths for record, existing paths for verify or check")
    practice, coarse = study.locked(pin)
    names = [d.REFERENCE, *study.words(practice["drawings"], study.N)]
    stamp = source(pin)
    if phase == "check":
        old = d.read(study.RESULT, expected)
        data = d.read(study.TAPE, old["archive"], study.MAX, packed=True)
    else:
        data = fine.collect(root, names, stamp)
    runner.control(d.REFERENCE, data[d.REFERENCE])
    doc, updated = study.results(practice, coarse, data)
    raw = d.encode(data)
    if len(raw) > study.MAX:
        raise ValueError("Excessive measurement size")
    if fresh:
        search.m.f.budget(study.RESULT.parent, reserve, 2 * study.MAX)
        search.src.write_once(study.TAPE, gzip.compress(raw, compresslevel=6, mtime=0), False)
    sha = digest(study.TAPE)
    if d.read(study.TAPE, sha, study.MAX, packed=True) != data:
        raise ValueError("Different training measurements")
    report = dict(version=study.VERSION, **stamp, **doc, repeated=len(names) * 1280, archive=sha)
    search.src.write_once(study.RESULT, d.encode(report), not fresh)
    posted = digest(study.RESULT)
    _, a, b = study.games(posted)
    if (expected and posted != expected) or not (a == coarse).all() or not (b == updated).all():
        raise ValueError("Different reward table")
    print(
        study.RESULT,
        posted,
        report["repeated"],
        doc["comparison"]["same"],
        doc["comparison"]["fine_loss"],
    )
