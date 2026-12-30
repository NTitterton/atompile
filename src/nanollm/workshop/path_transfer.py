"""Verify complete drawings on the final quarter-step grid of the tooth study."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import path_transfer as judge
from atompile.fetch import digest

from . import reversible_trials as previous

o, q, first = previous.o, judge.q, previous.prior
SPEC = Path("configs/path-transfer.json")
PIN = "801d3bc1dd6aaa9c79a9caaecc3d314722e270e535afa94b8947f0ea150f6251"
ROOT = Path("runs/path-transfer")
REPORT = Path("reports/path-transfer.json")
RAW = Path("reports/path-transfer.json.gz")
CHUNK = previous.CHUNK
N = q.SIZE // CHUNK


def sources(pin):
    if pin != PIN:
        raise ValueError("Unrecognized plan")
    cfg = o.s.verify_file(SPEC, pin)

    def read(key):
        path = Path("reports") / (key + ".json")
        return o.s.verify_file(path, cfg["records"][str(path)])

    selection = read("reversible-teeth-plan")
    optima = read("direction-changes")
    evidence = read("tooth-path")
    table = read("angle-library")
    expected = sorted(
        set(optima["roster"]) | set(evidence["hybrids"]) | set(selection["roles"].values())
    )
    if (
        cfg["words"] != expected
        or len(expected) != 25
        or set(evidence["hybrids"]) != set(judge.p.hybrids())
        or [judge.p.PLUS, judge.p.SHARE.denominator] != evidence["positive"]
        or optima["library"] != cfg["records"]["reports/angle-library.json"]
        or selection["angular"] != optima["library"]
        or table["kernel"] != digest(o.t.parts.LIBRARY)
        or cfg["positions"] != q.SIZE
        or cfg["lags"] != len(o.t.lag_grid(True))
        or cfg["bisections"] != first.grid.STEPS
        or tuple(cfg["site"]) != q.game.PILOT
        or cfg["loads"] != list(judge.t.follow.LOADS)
        or (cfg["step"], cfg["initial"], cfg["denominator"]) != (4, 3, 1024)
        or any(
            evidence["source_code"][m.__name__] != digest(Path(m.__file__))
            for m in (judge.p, judge.t, q, q.ring, o)
        )
    ):
        raise ValueError("Incompatible nominations, geometry or sampling grid")
    judge.validate(evidence["proofs"])
    return cfg, optima["changes"], evidence["proofs"]


def header(pin):
    cfg, _, _ = sources(pin)
    drawings = {}
    for word in cfg["words"]:
        _, description = o.p.assembly(word)
        if not o.p.eligible(word) or description["mass_mDa"] != o.a.m.MASS:
            raise ValueError("Ineligible transition drawing")
        drawings[word] = description
    return dict(
        version="path-transfer-1",
        spec=pin,
        drawings=drawings,
        code={
            **o.header()["sources"],
            **o.a.modules(judge, judge.p, judge.t, previous, first.grid, judge.t.follow),
            __name__: digest(Path(__file__)),
        },
        kernel=digest(o.t.parts.LIBRARY),
    )


def measure(mesh, block, reverse):
    q.game.integer(block, N)
    positions = np.array([judge.angles(block * CHUNK + i) for i in range(CHUNK)])
    lags = o.t.lag_grid(True)
    site = q.game.PILOT
    values = np.empty((CHUNK, 2), dtype="<i4")
    residual = 0.0
    order = np.arange(CHUNK)[:: -1 if reverse else 1]
    for ix in np.array_split(order, CHUNK // (8 if reverse else 16)):
        angles = positions[ix]
        raw = mesh.contacts(o.f.coords(mesh, site, angles[:, None], lags))
        values[ix], err = first.grid.bisect(mesh, site, angles, lags, raw, judge.t.follow.LOADS)
        residual = max(residual, err)
    return dict(refined=values.tolist(), residual=residual)


def trial(job):
    folder, word, block, desc, reverse, reserve = job
    dest = previous.path(folder, word, block)
    o.a.m.f.budget(folder, reserve, 1_000_000)
    if dest.is_symlink():
        raise ValueError("Invalid destination")
    if reverse or not dest.exists():
        mesh, d = o.p.assembly(word)
        if d != desc:
            raise ValueError("Inconsistent assembly")
        o.scan.write_once(dest, o.a.WRITE(measure(mesh, block, reverse)), reverse)
    return digest(dest)


def run(root, pin, workers, reverse, reserve):
    if root.is_symlink() or type(workers) is not int or not 1 <= workers <= 6:
        raise ValueError("Invalid destination or worker count")
    inputs = header(pin)
    if not reverse:
        root.mkdir(exist_ok=True, mode=0o700, parents=True)
    o.a.m.f.budget(root, reserve, 2 * o.LIMIT)
    o.scan.write_once(
        root / "inputs.json",
        o.a.WRITE(inputs),
        True if reverse else (root / "inputs.json").exists(),
    )
    jobs = [
        (root, w, b, inputs["drawings"][w], reverse, reserve) for w, b in previous.blocks(inputs)
    ]
    order = -1 if reverse else 1
    track = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sig in pool.map(trial, jobs[::order]):
            track.append(sig)
            print("repeat" if reverse else "measure", len(track), "of", len(jobs), flush=True)
    data = o.a.WRITE(track[::order])
    o.scan.write_once(root / "first.json", data, reverse or (root / "first.json").exists())
    if reverse:
        target = root / "repeat.json"
        o.scan.write_once(target, data, target.exists())


def collect(root, meta):
    if root.is_symlink():
        raise ValueError("Invalid study directory")
    o.scan.write_once(root / "inputs.json", o.a.WRITE(meta), True)
    expected = {"inputs.json", "first.json", "repeat.json"}
    track = []
    items = {}
    for word, index in previous.blocks(meta):
        path = previous.path(root, word, index)
        if path.is_symlink() or path.stat().st_size > 1_000_000:
            raise ValueError("Unexpected observations")
        block = o.a.m.s.read(path)
        if set(block) != {"refined", "residual"} or not 0 <= block["residual"] <= 1e-5:
            raise ValueError("Invalid direct measurements")
        judge.t.results.checked(block["refined"], CHUNK, 2)
        track.append(digest(path))
        expected.add(path.name)
        item = items.setdefault(word, dict(refined=[], residual=0.0))
        item["refined"].extend(block["refined"])
        item["residual"] = max(item["residual"], block["residual"])
    for name in ("first", "repeat"):
        o.scan.write_once(root / (name + ".json"), o.a.WRITE(track), True)
    if {p.name for p in root.iterdir()} != expected:
        raise ValueError("Extraneous measurement files")
    return items


def pack(root, pin, verify, reserve):
    inputs = header(pin)
    cfg, changes, proofs = sources(pin)
    table = collect(root, inputs) if root is not None else o.decode(RAW)
    outcome = judge.grade(table, cfg["words"], changes, proofs)
    stored = o.write(table, RAW, verify, reserve)
    o.s.record(REPORT, dict(**inputs, raw=stored, results=outcome), verify)
