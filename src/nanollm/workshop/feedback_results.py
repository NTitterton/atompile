"""Open signed Load Feedback tables after locking all blind submissions."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from atompile import feedback_results as s
from atompile.fetch import digest

from . import feedback_players as players

grid, b, api = players.grid, players.b, s.api
OUT = Path("reports/load-feedback-results.json")
DETAIL = Path("reports/load-feedback-results.json.gz")
LIMIT = 28_000_000


def site(panels, probes, blocked, *, reverse):
    step = -1 if reverse else 1
    if (
        len(probes) != api.BANDS
        or len(panels) != 2
        or panels[0].site != panels[1].site
        or {p.phase for p in panels} != set(api.PHASES)
        or any(p.phases != 2 or p.draft != probes[0].draft for p in probes)
    ):
        raise ValueError("Different phases or starting gears")
    windows = sum(api.c.windows(t.sums()) for t in panels[::step])
    catalog = s.g.catalog(probes[0].draft)
    direct = sum(s.g.direct(t, catalog[::step])[:, ::step] for t in panels[::step])
    for j in range(api.BANDS)[::step]:
        yield j, s.g.score_band(probes[j], blocked, windows, direct, j)


def collect(root, probes, blocked, picks, *, reverse):
    rows = []
    for i in range(api.SITES)[:: -1 if reverse else 1]:
        batch = probes[i * api.BANDS : (i + 1) * api.BANDS]
        panels = [grid.read(root, (i, p)) for p in api.PHASES]
        for j, results in site(panels, batch, blocked, reverse=reverse):
            rows.append(s.measure(i * api.BANDS + j, batch[j], results, picks))
        if i % 8 == 0:
            print("checked", i, flush=True)
    return sorted(rows, key=lambda x: x["id"])


def stored():
    if DETAIL.is_symlink() or not DETAIL.is_file() or DETAIL.stat().st_size > LIMIT:
        raise ValueError("Missing or excessive results")
    with gzip.open(DETAIL, "rb") as stream:
        body = stream.read(LIMIT + 1)
    if len(body) > LIMIT:
        raise ValueError("Oversized result file")
    rows = json.loads(body)
    if b.a.WRITE(rows) != body:
        raise ValueError("Unexpected results format")
    return rows


def grade(pin, labels, root, verify, reserve):
    # Refuse to open even one response until the decision file is checked.
    note, probs, obs = players.locked(pin, labels)
    initial = b.sweep.verify_file(players.inputs.REPORT, note["observations"])
    players.r.cache.budget(OUT.parent, reserve, LIMIT + 3_000_000)
    picks = note["picks"]
    blocked = b.t.excluded()
    if root is None:
        if not verify:
            raise ValueError("First evaluation needs full measurements")
        rows = stored()
    else:
        if grid.collect(root, players.q.PLAN) != grid.s.verify_file(grid.TABLES, initial["tables"]):
            raise ValueError("Different signed measurements")
        rows = collect(root, obs, blocked, picks, reverse=verify)
    scores = s.grade(rows, obs, blocked, picks, probs)
    if not verify:
        body = b.a.WRITE(rows)
        if len(body) > LIMIT or DETAIL.is_symlink() or DETAIL.exists() or OUT.exists():
            raise ValueError("Use fresh output paths and check recording limits")
        b.a.scan.write_once(DETAIL, gzip.compress(body, compresslevel=6, mtime=0), False)
    if rows != stored():
        raise ValueError("Different trial results")
    info = dict(
        version="load-feedback-results-1",
        protocol=grid.PIN,
        tables=initial["tables"],
        choices=pin,
        training=note["training"],
        original=note["original"],
        models=note["models"],
        raw=digest(DETAIL),
        observations=note["observations"],
        results=scores,
        source={
            **players.source(),
            **b.a.modules(s, s.old, players),
            __name__: digest(Path(__file__)),
        },
    )
    b.sweep.record(OUT, info, verify)
    return digest(OUT)
