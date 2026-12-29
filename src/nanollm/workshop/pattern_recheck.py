"""Fresh full drawings, with the original interpolation and a doubled angular grid."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import pattern_grids as grids
from atompile.fetch import digest

from . import pattern_teacher as teacher

s = teacher.sweeps
f, t, c, game, a = s.f, s.f.t, s.c, s.game, s.a
RAW = Path("reports/pattern-checks.json.gz")
LIMIT = 12_000_000
STEPS = 32


def bisect(mesh, location, turns, lags, fields, loads):
    """Choose brackets jointly, then independently refine each stable load zero."""
    applied = np.asarray(loads)
    index = f.first(lags, fields, applied, mesh.follower.period)
    codes = np.where(index < 0, c.MIN - 1 - index, 0).astype("<i4")
    row, col = np.nonzero(index >= 0)
    if not len(row):
        return codes, 0.0
    j = index[row, col]
    lo, hi = lags[j], lags[j + 1]
    angles = turns[row]
    torque = applied[col]

    def reactions(at):
        points = mesh.contacts(f.coords(mesh, location, angles, at))
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite equilibrium")
        return points

    for _ in range(STEPS):
        mid = (lo + hi) * 0.5
        left = reactions(mid)[:, 5] + torque / t.TORQUE > 0
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    lag = (lo + hi) * 0.5
    values = reactions(lag)
    codes[row, col] = f.entries(lag, values, torque)
    c.valid(codes)
    error = float(np.max(np.abs(values[:, 5] * t.TORQUE + torque)))
    if not 0 <= error <= 1e-5:
        raise ValueError("Unresolved final torque")
    return codes, error


def direct(spec, blocked, reverse=False):
    request = grids.coordinates(spec)
    word = spec["word"]
    mesh, description = f.p.assembly(word)
    if f.p.eligible(word) != (game.read(word) not in blocked) or description["name"] != word:
        raise ValueError("Different balance status or gear")
    loc = game.placement("test", spec["site"])
    observed = f.direct(loc, word, request.loads)
    lags = t.lag_grid(True)
    result = np.empty((512, 8), dtype="<i4")
    all_turns = np.arange(512)
    residual = 0.0
    for ids in np.array_split(all_turns[::-1] if reverse else all_turns, 64 if reverse else 32):
        turns = ids / 32
        fields = mesh.contacts(f.coords(mesh, loc, turns[:, None], lags))
        result[ids], err = bisect(mesh, loc, turns, lags, fields, request.loads)
        residual = max(residual, err)
    return dict(**spec, original=observed.tolist(), refined=result.tolist(), residual=residual)


def binding(seal, test):
    cfg = a.settings()["recheck"]
    if (
        cfg["site_indices"] != list(grids.SITES)
        or cfg["players"] != list(grids.NAMES)
        or cfg["band"] != grids.BAND
        or len(t.lag_grid(True)) != 1401
        or a.scan.BISECTIONS != STEPS
    ):
        raise ValueError("Wrong recheck plan")
    return dict(
        version="pattern-checks-1",
        spec=a.PIN,
        ledger=s.LEDGER,
        choices=seal,
        test=test,
        bisections=STEPS,
        kernel=digest(t.parts.LIBRARY),
        sources={
            **a.modules(f, t, a, grids, game, c, s, teacher, f.p),
            "script": digest(Path(__file__)),
        },
    )


def trial(job):
    root, i, spec, repeat, reserve = job
    file = root / f"{i:02d}.json"
    a.m.f.budget(root, reserve, 1_000_000)
    if repeat and not file.is_file():
        raise ValueError("No original recording")
    row = direct(spec, teacher.excluded(), repeat)
    a.scan.write_once(file, a.WRITE(row), repeat)
    return dict(i=i, sha256=digest(file))


def run(root, designs, meta, repeat, workers, reserve):
    if not 1 <= workers <= 16 or root.is_symlink():
        raise ValueError("Unexpected root or worker count")
    if not repeat:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, reserve, 35_000_000)
    a.scan.write_once(root / "plan.json", a.WRITE(meta), repeat)
    jobs = [(root, i, spec, repeat, reserve) for i, spec in enumerate(grids.jobs(designs))]
    book = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for entry in pool.map(trial, jobs):
            book.append(entry)
            print("verified" if repeat else "observed", len(book), "of", len(jobs), flush=True)
    a.scan.write_once(root / "first.json", a.WRITE(book), repeat)
    if repeat:
        a.scan.write_once(root / "second.json", a.WRITE(book), False)


def packed(root, meta, designs):
    a.scan.write_once(root / "plan.json", a.WRITE(meta), True)
    records = []
    book = []
    for i, spec in enumerate(grids.jobs(designs)):
        path = root / f"{i:02d}.json"
        if path.is_symlink() or root.is_symlink() or path.stat().st_size > 1_000_000:
            raise ValueError("Unexpected torque record")
        book.append(dict(i=i, sha256=digest(path)))
        row = json.loads(path.read_bytes())
        if any(row[k] != v for k, v in spec.items()):
            raise ValueError("Mismatched drawing")
        records.append(row)
    for key in ("first", "second"):
        a.scan.write_once(root / (key + ".json"), a.WRITE(book), True)
    return records


def load():
    if RAW.is_symlink() or RAW.stat().st_size > LIMIT:
        raise ValueError("Unexpected torque archive")
    with gzip.open(RAW, "rb") as r:
        data = r.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Oversized torque archive")
    rows = json.loads(data)
    if a.WRITE(rows) != data:
        raise ValueError("Unstable torque table")
    return rows


def finish(root, meta, designs, verify, reserve):
    a.m.f.budget(RAW.parent, reserve, 2 * LIMIT)
    if not verify:
        rows = packed(root / "direct", meta, designs)
        blob = a.WRITE(rows)
        if len(blob) > LIMIT:
            raise ValueError("Too many check results")
        if not RAW.exists():
            with RAW.open("xb") as file:
                file.write(gzip.compress(blob, mtime=0))
        if load() != rows:
            raise ValueError("Altered packed table")
    rows = load()
    report = grids.report(
        rows, designs, teacher.excluded(), lambda i: s.load_raw("test", s.file(root / "test", i))
    )
    note = dict(**meta, raw=digest(RAW), payload=a.stamp(rows), checks=report)
    s.record(f.DIRECT, note, verify)
    return note
