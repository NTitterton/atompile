"""Grade frozen reply choices from the same signed tables as the previous players."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

from atompile import reply_results as s
from atompile.fetch import digest

from . import feedback_results as prior
from . import reply_players as players

b, api, grid = prior.b, prior.api, prior.grid
OUT = Path("reports/best-reply.json")
DETAIL = Path("reports/best-reply.json.gz")
LIMIT = 9_000_000


def collect(folder, probes, blocked, combined, rows, reverse):
    out = []
    for i in range(api.SITES)[:: -1 if reverse else 1]:
        offset = i * api.BANDS
        local = probes[offset : offset + api.BANDS]
        panels = [grid.read(folder, (i, p)) for p in api.PHASES]
        for j, results in prior.site(panels, local, blocked, reverse=reverse):
            out.append(s.measure(offset + j, local[j], results, rows[offset + j], combined))
    return sorted(out, key=lambda item: item["id"])


def stored():
    if DETAIL.is_symlink() or not DETAIL.is_file() or DETAIL.stat().st_size > LIMIT:
        raise ValueError("Unexpected added trials")
    with gzip.open(DETAIL, "rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("Oversized trial file")
    rows = json.loads(raw)
    if b.a.WRITE(rows) != raw:
        raise ValueError("Noncanonical added measurements")
    return rows


def reconcile(result, previous):
    earlier = previous["results"]
    if result["possible"] != earlier["possible"] or not np.isclose(
        result["incumbent"], earlier["incumbent"], atol=1e-8, rtol=0
    ):
        raise ValueError("Different opportunities")
    for mode, details in result["modes"].items():
        for role in s.CONTROLS:
            group = details["methods"][role]
            for j, seed in enumerate(s.m.SEEDS):
                old = earlier["methods"][s.player(mode, seed, role)]
                if old["adopted"] != group["helped_by_seed"][j] or not np.isclose(
                    old["gain"], group["by_seed"][j], atol=1e-8, rtol=0
                ):
                    raise ValueError("Different grade for a matched control")


def grade(pin, parent, folder, verify, reserve):
    note, earlier, obs = players.locked(pin)
    history = b.sweep.verify_file(prior.OUT, parent)
    initial = b.sweep.verify_file(players.prior.inputs.REPORT, note["observations"])
    if (
        history["choices"] != note["controls"]
        or digest(prior.DETAIL) != history["raw"]
        or history["observations"] != note["observations"]
        or history["tables"] != initial["tables"]
    ):
        raise ValueError("Changed earlier results")
    players.r.cache.budget(OUT.parent, reserve, LIMIT + 2_000_000)
    controls = prior.stored()
    blocked = b.t.excluded()
    if folder is None:
        if not verify:
            raise ValueError("Need full tables first")
        added = stored()
    else:
        if grid.collect(folder, players.prior.q.PLAN) != grid.s.verify_file(
            grid.TABLES, history["tables"]
        ):
            raise ValueError("Different signed measurements")
        combined = s.join(earlier["picks"], note["picks"])
        added = collect(folder, obs, blocked, combined, controls, verify)
    result = s.grade(controls, added, obs, blocked, earlier["picks"], note["picks"])
    reconcile(result, history)
    if not verify:
        raw = b.a.WRITE(added)
        if len(raw) > LIMIT or DETAIL.is_symlink() or DETAIL.exists() or OUT.exists():
            raise ValueError("Fresh paths and bounded added records required")
        b.a.scan.write_once(DETAIL, gzip.compress(raw, compresslevel=6, mtime=0), False)
    if added != stored():
        raise ValueError("Different trial results")
    info = dict(
        version="best-reply-results-1",
        protocol=note["protocol"],
        choices=pin,
        earlier=parent,
        controls=note["controls"],
        tables=history["tables"],
        observations=note["observations"],
        raw=digest(DETAIL),
        models=note["models"],
        results=result,
        source={
            **players.source(),
            **b.a.modules(s, s.ref, s.ref.old, players, prior),
            __name__: digest(Path(__file__)),
        },
    )
    b.sweep.record(OUT, info, verify)
    return digest(OUT)
