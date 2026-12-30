"""Reduce crossed measurements to exact phase sums, then vary one factor at a time."""

from __future__ import annotations

import gzip
import json
import re
from itertools import permutations, product
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import rim_cross as x

TRAIN = Path("reports/fixed-rim-training.json")
FRESH = Path("reports/fixed-rim.json")
PRIOR = (
    "5cc78467b810c78b6cb96398369094903d83d5218c40878ad9991e6704eba3ca",
    "e496e41877ee4bb9bb9e2e2f0c1a502b993346c80967c6f1987d10aa29755d3c",
)
RESULT = Path("reports/rim-cross.json")
DATA = Path("reports/rim-cross-phases.json.gz")
LIMIT = 4_000_000
PHASES = {"train": (0,), "test": (1, 3), "all": (0, 1, 2, 3), "p1": (1,), "p2": (2,), "p3": (3,)}
FACTORS = ("placement", "loads", "angles")
c, a, tables = x.c, x.a, x.tables
SHAPE = (2, 4, 74)


def previous(ticks, site, panel):
    part = x.PARTS[site // 64]
    turns = [tables.turn64(part, j) for j in range(tables.part_size(part))]
    for k, word in enumerate(x.WORDS):
        old = panel[word]
        if not np.array_equal(ticks[k, turns, x.SLICES[part]], old):
            raise ValueError("Different signed response at a previous setting")
    return len(turns) * len(tables.LOADS[part]) * 2


def reduce_site(ticks, info):
    if ticks.dtype != np.dtype("<i4") or ticks.shape != x.SHAPE:
        raise ValueError("Wrong angular panel")
    # Keep the four disjoint phases separate so every denominator is explicit.
    grid = ticks.reshape(2, 256, 4, 74)
    cost = c.square(grid).sum(axis=1)
    missed = grid < -c.MAX
    clipped = (np.abs(grid.astype(np.int64)) > c.CLIP) & ~missed
    return dict(
        **info,
        sums=cost.tolist(),
        missed=missed.sum(1).tolist(),
        clipped=clipped.sum(1).tolist(),
    )


def verified(row, i):
    check = row["check"]
    if (
        row["site"] != i
        or set(row) != {"site", "sha256", "check", "sums", "missed", "clipped"}
        or not re.fullmatch("[a-f0-9]{64}", row["sha256"])
    ):
        raise ValueError("Different site proof")
    x.validate(check)
    sums, missed, clipped = (np.asarray(row[k]) for k in ("sums", "missed", "clipped"))
    if (
        any(
            array.shape != SHAPE or array.dtype.kind != "i" or (array < 0).any()
            for array in (sums, missed, clipped)
        )
        or (missed > 256).any()
        or (clipped > 256).any()
        or (clipped + missed > 256).any()
        or (sums < missed * c.MISS**2 + clipped * c.CLIP**2).any()
        or (sums > missed * c.MISS**2 + (256 - missed) * c.CLIP**2).any()
    ):
        raise ValueError("Invalid phase cost or counts")
    return sums, missed, clipped


def score(total, missed, clipped, placement, loads, angles):
    torques = tables.LOADS[loads]
    n = 256 * len(PHASES[angles])
    site, index = divmod(int(total.argmax()), len(torques))
    span, axial, register = tables.installation(placement, site)
    peak = int(total[site, index])
    # Even an all-stop scan fits in int64 for one load, but not for every installation.
    summed = sum(map(int, total.flat))
    return dict(
        worst_ticks=peak,
        worst=peak / (n * c.TICKS**2),
        mean_ticks_sum=summed,
        mean=summed / (total.size * n * c.TICKS**2),
        missed=int(missed.sum()),
        clipped=int(clipped.sum()),
        witness=dict(
            site=site, span_mA=span, axial_mA=axial, register=register, torque=torques[index]
        ),
    )


def cell(arrays, placement, loads, angles):
    first = x.PARTS.index(placement) * 64
    phases = PHASES[angles]
    fields = [
        values[first : first + 64, :, :, x.SLICES[loads]][:, :, phases, :].sum(axis=2)
        for values in arrays
    ]
    out = [score(*(arr[:, k] for arr in fields), placement, loads, angles) for k in range(2)]
    difference = out[1]["worst_ticks"] - out[0]["worst_ticks"]
    n = 256 * len(phases)
    return dict(
        placement=placement,
        loads=loads,
        angles=angles,
        n=n,
        repeated=out[0],
        edited=out[1],
        gap=difference / (n * c.TICKS**2),
        gap_ticks=difference,
        mean_gap=out[1]["mean"] - out[0]["mean"],
    )


def endpoints(cells):
    train = x.m.study.sweep.verify_file(TRAIN, PRIOR[0])
    test = x.m.study.sweep.verify_file(FRESH, PRIOR[1])
    for k, name in enumerate(("repeated", "edited")):
        for part, ref in (
            ("train", train["subsets"][x.WORDS[k]]),
            ("test", test["fixed"][("1", "16")[k]]),
        ):
            current = cells[(part, part, part)][name]
            expected = {key: ref[key] for key in current}
            expected["witness"] = {n: v for n, v in ref["witness"].items() if n != "word"}
            if current != expected:
                raise ValueError("Different original winner, witness or aggregate")


def changes(cells, name):
    """Put every peak on the denominator of the 1,024-point grid before subtracting."""
    peak = {
        k: (v["gap_ticks"] if name == "gap" else v[name]["worst_ticks"]) * (1024 // v["n"])
        for k, v in cells.items()
        if k[2] in x.PARTS
    }
    denominator = 1024 * c.TICKS**2
    totals = dict.fromkeys(FACTORS, 0)
    paths = []
    for order in permutations(range(3)):
        cur = ["train"] * 3
        path = []
        for j in order:
            old = peak[tuple(cur)]
            cur[j] = "test"
            delta = peak[tuple(cur)] - old
            totals[FACTORS[j]] += delta
            path.append(dict(factor=FACTORS[j], change=delta / denominator))
        paths.append(path)
    net = peak[("test",) * 3] - peak[("train",) * 3]
    if sum(totals.values()) != net * 6:
        raise ValueError("Marginal changes do not add up")
    return dict(
        net=net / denominator,
        average={k: v / (6 * denominator) for k, v in totals.items()},
        orders=paths,
    )


def grade(records):
    if len(records) != x.SIZE:
        raise ValueError("Incomplete crossed measurements")
    clean = [verified(row, i) for i, row in enumerate(records)]
    arrays = [np.stack(group) for group in zip(*clean, strict=True)]
    cells = {k: cell(arrays, *k) for k in product(x.PARTS, x.PARTS, PHASES)}
    endpoints(cells)
    checks = [r["check"] for r in records]
    return dict(
        study=x.identity(),
        scorer=digest(Path(__file__)),
        results=list(PRIOR),
        phases=digest(DATA),
        contacts=x.SIZE * x.VOL // 4,
        reproduced=64 * 2 * (256 * 38 + 512 * 36),
        direct={k: (max if k == "maximum_ticks" else sum)(r[k] for r in checks) for k in checks[0]},
        cells=list(cells.values()),
        changes={name: changes(cells, name) for name in ("repeated", "edited", "gap")},
    )


def saved():
    if DATA.is_symlink() or DATA.stat().st_size > LIMIT:
        raise ValueError("Invalid phase payload")
    with gzip.open(DATA, "rb") as fh:
        raw = fh.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized cost payload")
    records = json.loads(raw)
    if raw != a.WRITE(records):
        raise ValueError("Different phase encoding")
    return records


def pack(root, archive, verify):
    if root.is_symlink():
        raise ValueError("Linked experiment")
    x.WRITE(root / "settings.json", a.WRITE(x.identity(simulate=True)), True)
    db = tables.evidence(archive, sha256=x.ARCHIVE)
    sites = {part: tables.sites(db, part) for part in x.PARTS}
    records = [None] * x.SIZE
    count = 0
    for i in range(x.SIZE)[:: -1 if verify else 1]:
        group, site = divmod(i, 64)
        part = x.PARTS[group]
        panel = tables.panel(db, part, site, index=sites[part])
        ticks, info = x.read(root, i, repeated=True)
        count += previous(ticks, i, panel)
        # Reverse the 256 blocks, leaving their four physical phases in place.
        if verify:
            ticks = ticks.reshape(2, 256, 4, 74)[:, ::-1].reshape(x.SHAPE)
        records[i] = reduce_site(ticks, info)
    raw = a.WRITE(records)
    if len(raw) > LIMIT or DATA.is_symlink():
        raise ValueError("Invalid phase payload")
    if not verify and not DATA.exists():
        x.WRITE(DATA, gzip.compress(raw, mtime=0), False)
    if records != saved():
        raise ValueError("Different published phase costs")
    result = grade(records)
    if count != result["reproduced"]:
        raise ValueError("Incomplete replay of the two previous grids")
    x.m.study.sweep.record(RESULT, result, verify)
    return result


def check():
    result = grade(saved())
    x.WRITE(RESULT, a.WRITE(result), True)
    return result
