"""Full-gear torque equilibria at unused angles for three reversible drive layouts."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import reversible_results as scores
from atompile.fetch import digest

from . import angle_validation as prior
from . import reversible_search as pick

o = pick.old
q = o.q
CHUNK = 256
ROOT = Path("runs/reversible-teeth")
RAW = Path("reports/reversible-trials.json.gz")
OUT = Path("reports/reversible-teeth.json")


def location(delta):
    if type(delta) is not int or delta not in scores.DELTAS:
        raise ValueError("Unknown center distance")
    x, y, z, p = q.game.PILOT
    return (x + delta, y, z, p)


def fields(pin):
    plan = pick.nominations(pin)
    scores.validate(plan["roles"])
    cfg = pick.config()
    if (
        tuple(cfg["move_mA"]) != scores.DELTAS
        or tuple(cfg["loads_pN_nm"]) != scores.LOADS
        or len(o.t.lag_grid(True)) != 1401
        or prior.grid.STEPS != 32
    ):
        raise ValueError("Unexpected verification settings")
    modules = [
        Path(__file__),
        Path(scores.__file__),
        Path(prior.grid.__file__),
        Path(scores.check.__file__),
        Path(o.f.__file__),
    ]
    return dict(
        version="reversible-validation-1",
        spec=pick.SPEC,
        plan=pin,
        roles=plan["roles"],
        drawings=plan["drawings"],
        source={p.name: digest(p) for p in modules},
    )


def measure(mesh, delta, index, reverse):
    if type(index) is not int or not 0 <= index < q.SIZE // CHUNK:
        raise ValueError("Unexpected block")
    site = location(delta)
    turns = np.array([scores.angles(i + CHUNK * index) for i in range(CHUNK)])
    lags = o.t.lag_grid(True)
    full = np.empty((CHUNK, len(scores.LOADS)), dtype="<i4")
    residual = 0.0
    order = np.arange(CHUNK)[:: -1 if reverse else 1]
    for ids in np.array_split(order, CHUNK // (8 if reverse else 16)):
        values = mesh.contacts(o.f.coords(mesh, site, turns[ids, None], lags))
        full[ids], err = prior.grid.bisect(mesh, site, turns[ids], lags, values, scores.LOADS)
        residual = max(residual, err)
    return dict(refined=full.tolist(), residual=residual)


def path(folder, word, index):
    return folder / f"{word}.{index:02}.json"


def trial(job):
    folder, delta, word, description, index, reverse, reserve = job
    o.a.m.f.budget(folder, reserve, 1_000_000)
    dest = path(folder, word, index)
    if dest.is_symlink():
        raise ValueError("Redirected output")
    if reverse or not dest.exists():
        mesh, info = o.p.assembly(word)
        if info != description or not o.p.eligible(word):
            raise ValueError("Unmatched complete gear")
        data = measure(mesh, delta, index, reverse)
        o.scan.write_once(dest, o.a.WRITE(data), reverse)
    return digest(dest)


def blocks(meta):
    return [(word, i) for word in sorted(meta["drawings"]) for i in range(q.SIZE // CHUNK)]


def run(root, pin, delta, workers, reverse, reserve):
    location(delta)
    folder = root / str(delta)
    if (
        root.is_symlink()
        or folder.is_symlink()
        or type(workers) is not int
        or not 1 <= workers <= 6
    ):
        raise ValueError("Expected an isolated directory and one to six workers")
    meta = fields(pin)
    if not reverse:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    o.a.m.f.budget(folder, reserve, 2 * o.LIMIT)
    o.scan.write_once(folder / "inputs.json", o.a.WRITE(dict(**meta, delta=delta)), reverse)
    jobs = [
        (folder, delta, word, meta["drawings"][word], i, reverse, reserve)
        for word, i in blocks(meta)
    ]
    track = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for value in pool.map(trial, jobs):
            track.append(value)
            print(
                "repeat" if reverse else "measure", delta, len(track), "of", len(jobs), flush=True
            )
    o.scan.write_once(folder / "first.json", o.a.WRITE(track), reverse)
    if reverse:
        target = folder / "repeat.json"
        o.scan.write_once(target, o.a.WRITE(track), target.exists())


def collect(root, meta):
    if root.is_symlink() or {p.name for p in root.iterdir()} != {str(i) for i in scores.DELTAS}:
        raise ValueError("Unexpected site inventory")
    results = {}
    for delta in scores.DELTAS:
        folder = root / str(delta)
        if folder.is_symlink():
            raise ValueError("Unexpected site directory")
        o.scan.write_once(folder / "inputs.json", o.a.WRITE(dict(**meta, delta=delta)), True)
        track = []
        data = {}
        files = {"inputs.json", "first.json", "repeat.json"}
        for word, i in blocks(meta):
            source = path(folder, word, i)
            if source.is_symlink() or source.stat().st_size > 1_000_000:
                raise ValueError("Invalid trial path")
            files.add(source.name)
            track.append(digest(source))
            block = o.a.m.s.read(source)
            scores.check.checked(block["refined"], CHUNK, 2)
            if set(block) != {"refined", "residual"} or not 0 <= block["residual"] <= 1e-5:
                raise ValueError("Bad torque record")
            item = data.setdefault(word, dict(refined=[], residual=0.0))
            item["refined"].extend(block["refined"])
            item["residual"] = max(item["residual"], block["residual"])
        for label in ("first", "repeat"):
            o.scan.write_once(folder / (label + ".json"), o.a.WRITE(track), True)
        if files != {p.name for p in folder.iterdir()}:
            raise ValueError("Changed torque inventory")
        results[str(delta)] = data
    return results


def pack(root, pin, verify, reserve):
    meta = fields(pin)
    table = collect(root, meta) if root is not None else o.decode(RAW)
    report = scores.grade(table, meta["roles"])
    info = o.write(table, RAW, verify, reserve)
    o.s.record(OUT, dict(**meta, raw=info, results=report), verify)
