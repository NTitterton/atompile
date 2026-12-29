"""Optimize on four nested angle sets and remeasure every fixed choice."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from atompile import angle_transfer as metric
from atompile.fetch import digest

from . import angle_tables as m
from . import pattern_report as old

a, c, g = m.a, m.c, old.grid.grids
REPORT = Path("reports/angle-transfer.json")
OUTCOMES = Path("reports/angle-transfer.json.gz")
LIMIT = 36_000_000


def parents():
    cfg = m.settings()
    if (
        cfg["design"] != {k: list(v) for k, v in metric.GRIDS.items()}
        or tuple(cfg["validation"]) != metric.ODD
        or tuple(cfg["periods"]) != tuple(metric.PERIOD.values())
        or metric.UNSEEN != m.PHASES
    ):
        raise ValueError("Unregistered angular split")
    original = m.s.verify_file(old.STUDY, cfg["files"][str(old.STUDY)])
    with gzip.open(old.TABLE, "rb") as stream:
        raw = stream.read(old.LIMIT + 1)
    if len(raw) > old.LIMIT:
        raise ValueError("Oversized original scores")
    archive = json.loads(raw)
    if (
        old.raw_table(archive, True) != original["results"]
        or a.stamp(archive) != original["payload"]
        or [r["id"] for r in archive] != list(range(480))
    ):
        raise ValueError("Unmatched published choices")
    return archive, original["metrics"]["players"]


def read_outcomes(path=OUTCOMES):
    if path.is_symlink() or path.stat().st_size > LIMIT:
        raise ValueError("Unexpected outcome file")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized angle outcomes")
    result = json.loads(raw)
    if a.WRITE(result) != raw:
        raise ValueError("Noncanonical angle data")
    return result


def write_outcomes(rows, verify, path=OUTCOMES):
    if not verify:
        data = a.WRITE(rows)
        if len(data) > LIMIT or path.is_symlink():
            raise ValueError("Unexpected outcomes")
        with path.open("xb") as file:
            file.write(gzip.compress(data, mtime=0))
    if read_outcomes(path) != rows:
        raise ValueError("Changed choices or costs")
    return digest(path)


def column(panel, word, blocked):
    ticks = panel.at(word)
    missing = ticks < -c.MAX
    clipped = (ticks > c.CLIP) | ((ticks < -c.CLIP) & ~missing)
    penalty = int(m.game.read(word) in blocked) * c.ILLEGAL**2 * c.ANGLES
    losses = c.square(ticks).sum(axis=0) + penalty
    return np.column_stack((losses, missing.sum(axis=0), clipped.sum(axis=0)))


def reduce_band(col, band):
    chunk = c.band(col, band)
    return chunk[:, 0].tolist() + chunk[:, 1:].sum(axis=0).tolist()


def site_scores(panels, archive, blocked, reverse):
    if len(panels) != 8 or any(q.part != "test" for q in panels) or len(archive) != 15:
        raise ValueError("Need eight test grids and all fifteen bands")
    cache = {}
    sums = [q.sums() for q in panels]
    rows = []
    for band, archived in enumerate(archive):
        if archived["id"] % 15 != band:
            raise ValueError("Wrong question order")
        terms = [c.summed(x, band) for x in sums]
        optima = {}
        for name, indices in metric.GRIDS.items():
            loss = c.merged(terms[k] for k in indices)
            optima[name] = old.score.teacher.hindsight(loss, blocked, reverse)
        row = dict(id=archived["id"], frozen=archived["selected"], optima=optima, scores={})
        for word in sorted(set(metric.choices(row).values())):
            if word not in cache:
                cache[word] = [column(panel, word, blocked) for panel in panels]
            row["scores"][word] = [reduce_band(x, band) for x in cache[word]]
        metric.validate(row, archived, blocked)
        rows.append(row)
    return rows


def direct(panels, drawings, rows):
    """Compare the same phase using the 701-lag and 1,401-lag methods."""
    comparisons = []
    for row in drawings:
        g.coordinates(row)
        if row["word"] != rows[g.BAND]["frozen"][row["name"]] or row["id"] != rows[g.BAND]["id"]:
            raise ValueError("Different assembly for the direct calculation")
        dense = g.array(row["refined"], 512)
        coarse = g.array(row["original"], 256)
        phases = {}
        for phase, offset in ((0, 0), (4, 1)):
            local = c.band(panels[phase].at(row["word"]).T, g.BAND).T
            if phase == 4 and not np.array_equal(local, coarse):
                raise ValueError("Did not recover the exact published match")
            phases[str(phase)] = g.compare(local, dense[offset::2])
        comparisons.append({k: row[k] for k in ("name", "site", "word", "id")} | {"phases": phases})
    return comparisons


def solve(job):
    root, prior, site, archive, drawings, reverse = job
    panels = []
    for phase in metric.PHASES:
        path = m.s.file(prior / "test", site) if phase == 4 else m.files(root, (phase, site))[0]
        panels.append(m.s.load_raw("test", path))
    rows = site_scores(panels, archive, old.teacher.excluded(), reverse)
    return rows, direct(panels, drawings, rows)


def direct_totals(checks):
    if [(r["site"], r["name"]) for r in checks] != [(i, k) for i in g.SITES for k in g.NAMES]:
        raise ValueError("Incomplete full-drawing checks")
    summary = {}
    for phase in ("0", "4"):
        readings = [v["phases"][phase] for v in checks]
        result = {
            k: sum(r[k] for r in readings)
            for k in ("total", "changed", "recovered", "lost", "new_stop_reason", "common")
        }
        result["max_ticks"] = max(
            (r["max_ticks"] for r in readings if r["max_ticks"] is not None), default=None
        )
        if (
            result["total"] != 65536
            or result["changed"] > result["total"]
            or result["common"] + result["lost"] + result["recovered"] > result["total"]
        ):
            raise ValueError("Wrong full-drawing counts")
        summary[phase] = result
    return dict(summary=summary, drawings=checks)


def grade(rows, archived, previous):
    results = metric.score(rows, archived, old.teacher.excluded())
    before = results["frozen"]["original"]
    if set(before) != set(previous):
        raise ValueError("Changed original roster")
    for name, old_result in previous.items():
        n = old_result["submissions"]
        if before[name] != dict(
            entries=n,
            unique=old_result["unique"],
            full_period=n - old_result["periods"]["8"],
            unbalanced=n - old_result["balanced"],
            missed=old_result["measured_poses"] - old_result["acceptable_poses"],
            clipped=old_result["clipped"],
            mean=old_result["mean"],
            worst=old_result["worst"],
        ):
            raise ValueError(f"Changed baseline {name}")
    return results


def bind(plan, tables, rows, measurements, archived, previous):
    return dict(
        version="angle-transfer-1",
        spec=m.PIN,
        plan=plan,
        tables=tables,
        inputs=m.settings()["files"][str(old.STUDY)],
        outcomes=digest(OUTCOMES),
        payload=a.stamp(rows),
        sources={
            **a.modules(metric, m, g, old, old.teacher, old.score.teacher),
            "implementation": digest(Path(__file__)),
        },
        direct=direct_totals(measurements),
        metrics=grade(rows, archived, previous),
    )


def check(plan, tables):
    archive, previous = parents()
    sealed = m.s.verify_file(m.TABLES, tables)
    if sealed["plan"] != plan or digest(m.PLAN) != plan:
        raise ValueError("Mismatched table inputs")
    doc = json.loads(REPORT.read_bytes())
    rows = read_outcomes()
    direct_rows = doc["direct"]["drawings"]
    for result, prior in zip(direct_rows, old.grid.load(), strict=True):
        if any(result[k] != prior[k] for k in ("name", "site", "word", "id")):
            raise ValueError("Changed direct comparison")
    m.s.record(REPORT, bind(plan, tables, rows, direct_rows, archive, previous), True)


def run(args):
    archive, previous = parents()
    verified = m.s.verify_file(m.TABLES, args.tables)
    if m.collect(args.root, args.prior, args.plan) != verified:
        raise ValueError("Grid changed before use")
    a.m.f.budget(REPORT.parent, args.output_reserve_gb, 2 * LIMIT)
    comparisons = old.grid.load()
    jobs = [
        (
            args.root,
            args.prior,
            site,
            archive[15 * site : 15 * site + 15],
            [r for r in comparisons if r["site"] == site],
            args.verify,
        )
        for site in range(m.SITES)
    ]
    rows, measurements = [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for block, matched in pool.map(solve, jobs):
            rows.extend(block)
            measurements.extend(matched)
            if len(rows) % 120 == 0:
                print("scored", len(rows), "requests", flush=True)
    write_outcomes(rows, args.verify)
    result = bind(args.plan, args.tables, rows, measurements, archive, previous)
    m.s.record(REPORT, result, args.verify)
