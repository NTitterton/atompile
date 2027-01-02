"""Expand the earlier fine screen without replacing any of its 26 observations."""

from __future__ import annotations

import gzip
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from atompile import rim_survey as f
from atompile.fetch import digest

from . import fine_cuts as fine

d, runner, search = f.d, fine.runner, fine.search
PHASES = runner.PHASES
CLI = Path("scripts/workshop/rim_survey.py")


def source(pin):
    return dict(
        plan=pin,
        protocol=f.PIN,
        prior=runner.header(digest(f.previous.SELECT)),
        study=digest(Path(f.__file__)),
        runner=digest(Path(__file__)),
        tool=digest(CLI),
    )


def prepare(verify, reserve):
    out = f.PLAN
    if out.is_symlink() or out.exists() != verify:
        raise ValueError("Use a fresh plan or confirm the published survey")
    plan = f.schedule()
    search.m.f.budget(out.parent, reserve, d.LIMIT)
    search.src.write_once(out, d.encode(plan), verify)
    print(out, digest(out), plan["new"], plan["launches"], flush=True)


def controls(fields):
    _, _, old = f.inputs(f.settings())
    grid = search.x.reduce_fields(runner.f.fields(fields), 1, 1)
    for w in [d.REFERENCE, *f.settings()["previous"].values()]:
        params = search.x.params(w, rebuild=True)
        expected = {k: v.pack() for k, v in old[w].items()}
        for reverse in (False, True):
            if runner.evaluate(w, grid, params, reverse) != expected:
                raise ValueError("Changed historical estimate")
        print("Restored", w, 1280, d.stamp(expected), flush=True)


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
    search.m.f.budget(root, reserve, 4 * f.LIMIT)
    stamp = source(pin)
    grid = search.x.reduce_fields(runner.f.fields(fields), 1, 1)
    params = {}

    def generate(w):
        return runner.evaluate(w, grid, params[w], reverse)

    def launch(w):
        return fine.pair(root, phase, w, stamp, generate)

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


# The original two traversals finished before a duplicate report key stopped
# packing. Keep the hash of the measuring code separate from the packer.
FIRST_RUNNER = "7df8490c2ce49f6705aefbbf68538b046a10c49844ac63d7b82ef01f44f20c81"


def archive(phase, pin, root, reserve):
    fresh = phase == "record"
    if (
        phase not in ("record", "verify", "check")
        or f.RAW.is_symlink()
        or f.REPORT.is_symlink()
        or f.REPORT.exists() == fresh
        or (not fresh and not f.RAW.is_file())
    ):
        raise ValueError("Use fresh output paths or a matched pair of files")
    plan = f.locked(pin)
    stamp = source(pin)
    if phase == "check":
        meta = d.read(f.REPORT, digest(f.REPORT))
        measured = meta["runner"]
    else:
        first = runner.path(root, "measure", d.REFERENCE)
        measured = d.read(first, digest(first), 50_000)["study"]["runner"]
    if measured not in (stamp["runner"], FIRST_RUNNER):
        raise ValueError("Unknown survey runner")
    writer = stamp["runner"]
    stamp["runner"] = measured
    if phase == "check":
        data = d.read(f.RAW, meta["archive"], f.LIMIT, packed=True)
    else:
        data = fine.collect(root, plan["measure"], stamp)
    stamp["transfer"] = stamp.pop("prior")
    runner.control(d.REFERENCE, data[d.REFERENCE])
    summary = f.rebuild(plan, data)
    raw = d.encode(data)
    if len(raw) > f.LIMIT:
        raise ValueError("Unexpected source size")
    if fresh and not f.RAW.exists():
        search.m.f.budget(f.REPORT.parent, reserve, 2 * f.LIMIT)
        search.src.write_once(f.RAW, gzip.compress(raw, compresslevel=6, mtime=0), False)
    sha = digest(f.RAW)
    if d.read(f.RAW, sha, f.LIMIT, packed=True) != data:
        raise ValueError("Changed archive")
    note = dict(
        version="rim-survey-1",
        writer=writer,
        **stamp,
        **summary,
        recorded=plan["launches"],
        repeated=plan["launches"],
        reused=len(plan["known"]) * 1280,
        control=1280,
        payload=d.stamp(data),
        archive=sha,
    )
    search.src.write_once(f.REPORT, d.encode(note), not fresh)
    value = digest(f.REPORT)
    f.read(value, deep=phase == "check")
    print(f.REPORT, value, note["excess"], note["nominations"], flush=True)
