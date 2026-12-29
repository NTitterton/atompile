"""Apply the frozen Whole Pattern proposals and recompute each hindsight comparison."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from atompile import pattern_results as score
from atompile.fetch import digest

from . import pattern_recheck as grid

s, a, teacher = grid.s, grid.a, grid.teacher
STUDY = Path("reports/whole-pattern.json")
TABLE = Path("reports/pattern-grades.json.gz")
LIMIT = 12_000_000


def solve(task):
    root, site, designs, verify = task
    panel = s.load_raw("test", s.file(root / "test", site))
    return score.one_site(panel, site, designs, teacher.excluded(), reverse=verify)


def raw_table(rows, verify):
    content = a.WRITE(rows)
    if len(content) > LIMIT or TABLE.is_symlink():
        raise ValueError("Unexpected grade storage")
    if not verify and not TABLE.exists():
        with TABLE.open("xb") as file:
            file.write(gzip.compress(content, mtime=0))
    if TABLE.stat().st_size > LIMIT:
        raise ValueError("Oversized results")
    with gzip.open(TABLE, "rb") as file:
        data = file.read(LIMIT + 1)
    if data != content or json.loads(data) != rows:
        raise ValueError("Different action outcomes or optima")
    return digest(TABLE)


def verify_sampling(readings, rows):
    for job in readings:
        target = rows[job["id"]]
        key = job["name"]
        x = score.observed(target, key)
        local = job["local"]
        if (
            target["selected"][key] != job["word"]
            or x["illegal"] != local["illegal"]
            or score.worst(x) / score.SCALE != local["worst"]
            or sum(x["missed"]) != local["missed"]
            or not np.isclose(
                sum(x["cost"]) / (score.SCALE * 8), local["mean"], rtol=1e-14, atol=1e-12
            )
        ):
            raise ValueError("Different local table for the same proposal")


def study(root, seal, test, recheck, workers, reserve, verify):
    from . import pattern_players

    if not 1 <= workers <= 16:
        raise ValueError("Invalid worker count")
    a.m.f.budget(TABLE.parent, reserve, 2 * LIMIT)
    decision, _, (designs, loads, probs) = pattern_players.locked(seal)
    measured = s.validate(root, "test", test)
    if measured["seal"] != seal or measured["ledger"] != decision["ledger"]:
        raise ValueError("Different grade inputs")
    pinned = s.verify_file(s.f.DIRECT, recheck)
    if pinned != grid.finish(root, grid.binding(seal, test), designs, True, reserve):
        raise ValueError("Recheck mismatch")
    jobs = [(root, i, designs, verify) for i in range(score.game.SIZE["test"])]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for block in pool.map(solve, jobs):
            rows.extend(block)
            if len(rows) % 120 == 0:
                print("scored", len(rows), "cases", flush=True)
    verify_sampling(pinned["checks"]["rows"], rows)
    sha = raw_table(rows, verify)
    metrics = score.grade(rows, designs, loads, probs)
    record = dict(
        version="pattern-grades-1",
        spec=a.PIN,
        ledger=s.LEDGER,
        training=decision["training"],
        teacher=decision["teacher"],
        fit=decision["fit"],
        choices=seal,
        test=test,
        check=recheck,
        results=sha,
        payload=a.stamp(rows),
        sources={
            **a.modules(score, grid, score.p, score.a, score.game, score.c, score.teacher),
            "implementation": digest(Path(__file__)),
        },
        metrics=metrics,
    )
    s.record(STUDY, record, verify)
    return record
