"""Measure fixed full drawings at previously scored angles and at new midpoints."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import angle_results as results
from atompile.fetch import digest

from . import angle_search as search
from . import pattern_recheck as grid

q, a, f, t = search.q, search.a, search.f, search.t
SUMMARY = Path("reports/angle-validation.json")
RAW = Path("reports/angle-validation.json.gz")
OUT = Path("reports/angular-resolution.json")
CHUNK = 256
N = 2 * q.SIZE
ROOT = Path("runs/angle-validation")


def profile(mesh, indices, reverse):
    if (
        indices.ndim != 1
        or len(indices) % 16
        or indices.dtype.kind not in "iu"
        or (indices < 0).any()
        or (indices >= N).any()
    ):
        raise ValueError("Expected complete batches on the validation grid")
    period = mesh.follower.period
    lags = t.lag_grid(True)
    full = np.empty((len(indices), len(q.LEVELS)), dtype="<i4")
    old = np.empty((len(indices), 2), dtype="<i4")
    residual = 0.0
    order = np.arange(len(indices))
    if reverse:
        order = order[::-1]
    for loc in np.array_split(order, len(order) // (8 if reverse else 16)):
        ids = indices[loc]
        turns = ids / q.INTERVALS
        fields = mesh.contacts(t.coordinates(mesh, turns[:, None], lags))
        keep = ids % 2 == 0
        if keep.any():
            old[loc[keep]] = f.interpolate(lags, fields[keep], q.LEVELS[:2], period)
        full[loc], error = grid.bisect(mesh, q.game.PILOT, turns, lags, fields, q.LEVELS)
        residual = max(residual, error)
    return dict(
        interpolated=old[indices % 2 == 0].tolist(),
        refined=full.tolist(),
        residual=residual,
    )


def fields(pin):
    plan = search.picks(pin)
    return dict(
        version="angle-validation-1",
        plan=search.SPEC,
        library=plan["library"],
        choices=pin,
        drawings=plan["drawings"],
        chunks=N // CHUNK,
        loads=list(q.LEVELS),
        sources={
            **search.header()["sources"],
            **a.modules(search, grid),
            __name__: digest(Path(__file__)),
        },
        kernel=digest(t.parts.LIBRARY),
    )


def tasks(meta):
    if N % CHUNK or CHUNK % 16:
        raise ValueError("Invalid grid chunk")
    return [(word, i) for word in sorted(meta["drawings"]) for i in range(N // CHUNK)]


def path(root, word, i):
    q.game.read(word)
    q.game.integer(i, N // CHUNK)
    return root / f"{word}.{i:02d}.json"


def trial(job):
    root, word, i, description, reverse, reserve = job
    dest = path(root, word, i)
    if reverse and not dest.is_file() or dest.is_symlink():
        raise ValueError("Expected the original measurement")
    a.m.f.budget(root, reserve, 1_000_000)
    if reverse or not dest.exists():
        mesh, info = search.p.assembly(word)
        if info != description or not search.p.eligible(word):
            raise ValueError("Different assembly")
        ids = i * CHUNK + np.arange(CHUNK)
        data = profile(mesh, ids, reverse)
        search.scan.write_once(dest, a.WRITE(data), reverse)
    return digest(dest)


def run(root, pin, workers, reverse, reserve):
    metadata = fields(pin)
    if root.is_symlink() or type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("Unexpected output or worker count")
    if not reverse:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, reserve, 2 * search.LIMIT)
    a.scan.write_once(root / "inputs.json", a.WRITE(metadata), reverse)
    submissions = tasks(metadata)
    jobs = [
        (root, word, i, metadata["drawings"][word], reverse, reserve) for word, i in submissions
    ]
    track = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sha in pool.map(trial, jobs):
            track.append(sha)
            if len(track) % 4 == 0:
                print("checked" if reverse else "measured", len(track), "of", len(jobs), flush=True)
    a.scan.write_once(root / "first.json", a.WRITE(track), reverse)
    if reverse:
        a.scan.write_once(root / "repeat.json", a.WRITE(track), False)


def gathered(root, metadata):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Wrong validation directory")
    a.scan.write_once(root / "inputs.json", a.WRITE(metadata), True)
    track = []
    data = {}
    for word, i in tasks(metadata):
        part = path(root, word, i)
        if part.is_symlink() or part.stat().st_size > 1_000_000:
            raise ValueError("Unexpected validation records")
        track.append(digest(part))
        item = a.m.s.read(part)
        combined = data.setdefault(word, dict(interpolated=[], refined=[], residual=0.0))
        results.checked(item["interpolated"], CHUNK // 2, 2)
        results.checked(item["refined"], CHUNK, len(q.LEVELS))
        if set(item) != set(combined) or not 0 <= item["residual"] <= 1e-5:
            raise ValueError("Different full-gear fields")
        combined["interpolated"].extend(item["interpolated"])
        combined["refined"].extend(item["refined"])
        combined["residual"] = max(combined["residual"], item["residual"])
    for name in ("first", "repeat"):
        a.scan.write_once(root / (name + ".json"), a.WRITE(track), True)
    return data


def pack(root, pin, verify, reserve):
    metadata = fields(pin)
    data = gathered(root, metadata)
    status = search.write(data, RAW, verify, reserve)
    search.s.record(SUMMARY, dict(**metadata, **status), verify)


def earlier():
    previous = search.s.verify_file(a.scan.REPORT, search.config()["earlier_check"])
    if previous["archive"] != digest(a.scan.RAW):
        raise ValueError("Different prior full-gear results")
    raw = search.decode(a.scan.RAW, 38_000_000)
    if previous["reading_sha256"] != a.stamp(raw):
        raise ValueError("Different original contact measurements")
    return {
        word: [[q.cost.encode(a.scan.checked(y).entry()) for y in row] for row in raw[word]["64"]]
        for word in q.game.NOMINAL.values()
    }


def grade(pin, proof):
    header = search.s.verify_file(SUMMARY, proof)
    meta = fields(pin)
    body = search.decode(RAW)
    if header != dict(**meta, sha256=digest(RAW), payload=a.stamp(body)):
        raise ValueError("Changed full measurements")
    picks = search.picks(pin)
    library = search.tables(picks["library"])
    analysis = results.analysis(picks, library, body, earlier())
    return dict(
        version="angular-resolution-1",
        spec=search.SPEC,
        choices=pin,
        measurements=proof,
        sources=a.modules(results, results.g, results.c, q),
        results=analysis,
    )
