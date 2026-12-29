"""Score only the two sealed submissions. The check path needs no hidden table."""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from atompile import combination_results as g
from atompile.fetch import digest

from . import combination_forces as tables

b, q, a = tables.b, tables.q, tables.a
REPORT = Path("reports/tooth-combinations.json")
TABLE = Path("reports/combination-scores.json.gz")
LIMIT = 18_000_000


def load_rows(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid score archive")
    with gzip.open(path, "rb") as stream:
        raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Large score archive")
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != g.act.N or a.WRITE(rows) != raw:
        raise ValueError("Noncanonical scores or missing requests")
    return rows


def store(rows, verify):
    raw = a.WRITE(rows)
    if len(raw) > LIMIT or TABLE.is_symlink():
        raise ValueError("Unsuitable score file")
    if not verify:
        if TABLE.exists():
            raise ValueError("Use a new output")
        a.scan.write_once(TABLE, gzip.compress(raw, mtime=0), False)
    if load_rows(TABLE) != rows:
        raise ValueError("Different design costs or optima")
    return digest(TABLE)


def decisions(choices, seal):
    from . import combination_players as models

    if len(choices) != 2:
        raise ValueError("Specify both published submissions")
    book = b.sweep.verify_file(b.OBS, seal)
    probes = b.observations("test", seal)
    if (
        len(probes) != g.act.N
        or book["tables"] != digest(tables.REPORT)
        or book["frozen"] != tables.models([book["frozen"][k] for k in q.ORDERS])
    ):
        raise ValueError("Mismatched observations or fitted players")
    votes = {key: models.locked(key, pin, seal) for key, pin in zip(q.ORDERS, choices, strict=True)}
    submitted, attacks, probs = g.act.entries(probes, book["controls"], votes)
    source = {
        **a.modules(g, tables, g.w, g.act, g.a, g.q, g.c, g.c.ring),
        __name__: digest(Path(__file__)),
    }
    meta = dict(
        version="combination-scores-1",
        protocol=b.PIN,
        plan=book["plan"],
        training=digest(b.REPORT),
        models=book["frozen"],
        observations=seal,
        tables=book["tables"],
        submitted=dict(zip(q.ORDERS, choices, strict=True)),
        sources=source,
    )
    return meta, probes, submitted, attacks, probs


def task(job):
    root, i, drawings, probes, reverse = job
    pair = tables.measured(root, i)
    if reverse:
        pair = pair[::-1]
    return g.at_site(i, pair, drawings, probes, b.t.excluded(), reverse)


def run(root, meta, submissions, probes, workers, verify):
    if type(workers) is not int or not 1 <= workers <= 12:
        raise ValueError("Use 1 to 12 workers")
    tables.validate(root, meta["plan"], meta["tables"])
    jobs = []
    for i in range(len(q.LOCATIONS)):
        group = slice(i * q.BANDS, (i + 1) * q.BANDS)
        jobs.append(
            (
                root,
                i,
                {key: words[group] for key, words in submissions.items()},
                probes[group],
                verify,
            )
        )
    if verify:
        jobs.reverse()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for part in pool.map(task, jobs):
            rows.extend(part)
            if len(rows) % 60 == 0:
                print("verified" if verify else "scored", len(rows), "of", g.act.N, flush=True)
    return sorted(rows, key=lambda row: row["id"])


def report(meta, rows, probes, submissions, attacks, probs, sha):
    for row, probe in zip(rows, probes, strict=True):
        g.check_row(row, probe, b.t.excluded())
    return dict(
        **meta,
        rows=len(rows),
        results=sha,
        payload=a.stamp(rows),
        metrics=g.grade(rows, submissions, attacks, probs),
    )


def grade(root, choices, seal, *, workers, reserve, verify):
    a.m.f.budget(TABLE.parent, reserve, 2 * LIMIT)
    data = decisions(choices, seal)
    meta, probes, submissions, _, _ = data
    rows = run(root, meta, submissions, probes, workers, verify)
    study = report(meta, rows, *data[1:], store(rows, verify))
    b.sweep.record(REPORT, study, verify)
    return study


def check(pin):
    study = b.sweep.verify_file(REPORT, pin)
    data = decisions([study["submitted"][key] for key in q.ORDERS], study["observations"])
    rows = load_rows(TABLE)
    expected = report(data[0], rows, *data[1:], digest(TABLE))
    if expected != study:
        raise ValueError("Different results or aggregate")
    return expected
