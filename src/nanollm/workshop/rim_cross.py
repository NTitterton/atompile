"""Change placement, load panel and angular sampling for two fixed gears.

These are retrospective diagnostics. Never select or repair a gear here.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import fixed_tables as tables
from atompile.fetch import digest

from . import fixed_rim_measures as m

c, g, a = m.c, m.g, m.a
ARCHIVE = "ec31d6e6b5572c373333dd81054bac8d56de78e3504e454705bd5a621cace8fe"
PLAN = "442c3c99f540640d6d5f4c052923bafd53b7a5f24808ad100078d400ff89e28b"
PARTS = ("train", "test")
WORDS = ("0000000000000000", "3000000000033303")
SHAPE = (2, 1024, 74)
SIZE = 128
VOL = 4 * 2 * 1024 * 74
SLICES = {"train": slice(0, 38), "test": slice(38, 74)}
WRITE = a.scan.write_once


def location(i):
    group, site = divmod(g.integer(i, SIZE), 64)
    return (*tables.installation(PARTS[group], site), 0)


def identity(*, simulate=False):
    plan = m.study.sweep.verify_file(m.PLAN, PLAN)
    if (
        plan["source"] != m.identity()
        or plan["designs"] != m.WINNER
        or plan["slop"] != 1
        or tuple(plan["loads"]) != tables.LOADS["test"]
        or g.PHASE["train"] != 0
        or tuple(tables.word(j) for j in (0, 31)) != WORDS
        or tuple(plan["assignments"]["fixed"][k] for k in ("1", "16")) != WORDS
        or any(location(i) != g.placement("train", i) for i in range(64))
        or any(location(i + 64)[:3] != m.location(i) for i in range(64))
        or simulate
        and m.fixed(m.WINNER, PLAN) != plan
    ):
        raise ValueError("Changed endpoints, physical model or sampling scheme")
    return dict(
        version="rim-cross-1",
        archive=ARCHIVE,
        plan=PLAN,
        words=list(WORDS),
        loads={p: list(tables.LOADS[p]) for p in PARTS},
        sampling="turn64=0..1023",
        shape=list(SHAPE),
        locations=[list(location(i)) for i in range(SIZE)],
        source={**a.modules(tables), __name__: digest(Path(__file__))},
    )


def controls(i):
    """One independent whole-assembly check per subgrid, word and mounting."""
    return {(7 * g.integer(i, SIZE) + 257 * j) % SHAPE[1] for j in range(4)}


def sample(i, repeat):
    base = m.geometry()[0]
    lag = m.t.lag_grid()
    loc = location(i)
    step = -1 if repeat else 1
    words = WORDS[::step]
    seq = np.asarray([c.ring.digits(g.read(w)) for w in words])
    loads = {p: np.asarray(tables.LOADS[p][::step], dtype=np.int64) for p in PARTS[::step]}
    out = np.empty(SHAPE, dtype="<i4")
    check = dict(total=0, stops=0, different=0, maximum_ticks=0)
    points = controls(i)
    for j in range(SHAPE[1])[::step]:
        poses = m.f.coords(base, loc, j / 64, lag)
        fields, back = m.fields(poses, seq)
        for part, torques in loads.items():
            values = m.f.interpolate(lag, fields, torques, base.follower.period)[back]
            out[:, j, SLICES[part]] = values[::step, ::step]
            if j in points:
                for word, row in zip(words, values, strict=True):
                    full = m.direct(word, lag, poses, torques)
                    count = m.f.compare(full, row, 1)
                    for k in ("total", "stops", "different"):
                        check[k] += count[k]
                    check["maximum_ticks"] = max(check["maximum_ticks"], count["maximum_ticks"])
    c.valid(out)
    return out, check


def paths(root, i):
    key = f"site-{g.integer(i, SIZE):03d}"
    return root / (key + ".bin"), root / (key + ".json"), root / (key + ".repeat")


def validate(check):
    if (
        set(check) != {"total", "stops", "different", "maximum_ticks"}
        or not all(type(k) is int for k in check.values())
        or check["total"] != 2 * 4 * 74
        or min(check["stops"], check["different"]) < 0
        or check["stops"] + check["different"] > check["total"]
        or check["maximum_ticks"] != int(check["different"] > 0)
    ):
        raise ValueError("Invalid independent assembly checks")


def receipt(i, raw, check):
    if len(raw) != VOL:
        raise ValueError("Wrong byte count")
    validate(check)
    return dict(site=g.integer(i, SIZE), sha256=hashlib.sha256(raw).hexdigest(), check=check)


def read(root, i, *, repeated):
    grid, meta, repeat = paths(root, i)
    for p, cap in ((grid, VOL), (meta, 1024), (repeat, 1024)):
        if p == repeat and not repeated:
            continue
        if p.is_symlink() or not p.is_file() or p.stat().st_size > cap:
            raise ValueError("Missing or invalid measurement")
    raw = grid.read_bytes()
    info = receipt(i, raw, json.loads(meta.read_bytes())["check"])
    if meta.read_bytes() != a.WRITE(info) or repeated and repeat.read_bytes() != a.WRITE(info):
        raise ValueError("Different measurement or repeat")
    ticks = np.frombuffer(raw, dtype="<i4").reshape(SHAPE)
    c.valid(ticks)
    return ticks, info


def one(args):
    root, i, repeat = args
    path, record, proof = paths(root, i)
    if not repeat and path.is_file() and record.is_file():
        read(root, i, repeated=False)
        return
    ticks, check = sample(i, repeat)
    raw = ticks.tobytes()
    line = a.WRITE(receipt(i, raw, check))
    WRITE(path, raw, repeat)
    WRITE(record, line, repeat)
    if repeat:
        WRITE(proof, line, False)


def run(root, start, end, workers, reserve, *, repeat):
    if root.is_symlink() or not 0 <= start < end <= SIZE or not 1 <= workers <= 8:
        raise ValueError("Invalid interval, output or worker count")
    spec = identity(simulate=True)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    a.m.f.budget(root, reserve, SIZE * (VOL + 2048))
    WRITE(root / "settings.json", a.WRITE(spec), repeat)
    jobs = [(root, i, repeat) for i in range(start, end)]
    if repeat:
        for _, i, _ in jobs:
            read(root, i, repeated=False)
        jobs.reverse()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(pool.map(one, jobs), 1):
            print("repeat" if repeat else "measure", start, end, n, "of", len(jobs), flush=True)
