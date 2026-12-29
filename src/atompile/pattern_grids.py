"""Matched stationary torque checks at a second resolution, for fixed drawings only."""

from __future__ import annotations

import math

import numpy as np

from . import pattern_costs as c

game = c.game
SITES = (0, 5, 10, 15, 16, 21, 26, 31)
BAND = 7
NAMES = ("supervised-2731503", "league-2731503", "nominal-uniform", "nominal-indexed")


def jobs(designs):
    rows = []
    requests = game.requests("test")
    for site in SITES:
        index = site * game.BANDS["test"] + BAND
        for key in NAMES:
            row = designs[key]
            if len(row) != len(requests):
                raise ValueError("Missing decisions")
            word = row[index]
            game.read(word)
            rows.append(
                dict(id=index, site=site, name=key, word=word, loads=list(requests[index].loads))
            )
    return rows


def coordinates(row):
    if row["site"] not in SITES or row["name"] not in NAMES or row["id"] != row["site"] * 15 + BAND:
        raise ValueError("Wrong site, band or model")
    q = game.requests("test")[row["id"]]
    if row["loads"] != list(q.loads) or q.phase != 1:
        raise ValueError("Expected the same signed loads")
    game.read(row["word"])
    return q


def array(value, n):
    raw = np.asarray(value)
    if raw.shape != (n, 8) or raw.dtype.kind != "i":
        raise ValueError("Expected complete signed torque tables")
    c.valid(raw)
    return raw.astype("<i4", copy=False)


def compare(before, after):
    """Report changes in the reading or failure state at the same angle and load."""
    hit = before >= -c.MAX
    active = after >= -c.MAX
    delta = np.abs(before.astype(np.int64) - after)
    good = delta[hit & active]
    return dict(
        total=before.size,
        changed=int((delta != 0).sum()),
        recovered=int((~hit & active).sum()),
        lost=int((hit & ~active).sum()),
        new_stop_reason=int((~hit & ~active & (delta != 0)).sum()),
        common=len(good),
        max_ticks=int(good.max()) if len(good) else None,
    )


def summary(data, illegal):
    out = c.per_load(data, illegal)
    scale = len(data) * c.TICKS**2
    means = [v / scale for v in out["cost"]]
    missed = sum(out["missed"])
    clipped = sum(out["clipped"])
    rms = None if missed else math.sqrt(sum(out["unclipped"]) / (scale * 8))
    return dict(
        illegal=illegal,
        missed=missed,
        clipped=clipped,
        rms=rms,
        mean=sum(means) / 8,
        worst=max(means),
        worst_action=means.index(max(means)),
    )


def check(row, panel, blocked):
    q = coordinates(row)
    if panel.part != "test":
        raise ValueError("Use only the test grid")
    coarse = array(row["original"], 256)
    dense = array(row["refined"], 512)
    local = c.band(panel.at(row["word"]).T, BAND).T
    matching = compare(local, coarse)
    if (
        matching["recovered"] + matching["lost"] + matching["new_stop_reason"]
        or (matching["max_ticks"] or 0) > 1
    ):
        raise ValueError("Full and local calculations disagree")
    illegal = game.read(row["word"]) in blocked
    if type(row["residual"]) not in (int, float) or not 0 <= row["residual"] <= 1e-5:
        raise ValueError("Unexpected torque residual")
    matched = dense[q.phase :: 2]
    other = dense[1 - q.phase :: 2]
    return dict(
        match=matching,
        refinement=compare(coarse, matched),
        local=summary(local, illegal),
        direct=summary(coarse, illegal),
        same_angles=summary(matched, illegal),
        added_angles=summary(other, illegal),
        dense=summary(dense, illegal),
    )


def report(rows, designs, blocked, panel):
    specs = jobs(designs)
    records = []
    known = {}
    current = None
    for spec, row in zip(specs, rows, strict=True):
        if set(row) != set(spec) | {"original", "refined", "residual"} or any(
            row[k] != v for k, v in spec.items()
        ):
            raise ValueError("Wrong recheck drawing")
        if not current or current[0] != spec["site"]:
            current = (spec["site"], panel(spec["site"]))
        key = (spec["site"], spec["word"])
        details = (row["original"], row["refined"], row["residual"])
        if known.setdefault(key, details) != details:
            raise ValueError("Different repeated torque check")
        records.append(dict(**spec, **check(row, current[1], blocked)))
    by_player = {}
    for name in NAMES:
        study = [r for r in records if r["name"] == name]
        by_player[name] = {}
        for key in ("local", "direct", "same_angles", "added_angles", "dense"):
            data = [v[key] for v in study]
            by_player[name][key] = dict(
                games=len(data),
                failures=sum(x["missed"] for x in data),
                rejected=sum(x["illegal"] or bool(x["missed"]) for x in data),
                clipped=sum(x["clipped"] for x in data),
                mean=sum(x["mean"] for x in data) / len(data),
                worst=sum(x["worst"] for x in data) / len(data),
            )
    return dict(
        rows=records,
        unique=len(known),
        summary=by_player,
        total=sum(r["match"]["total"] for r in records),
        changed=sum(r["match"]["changed"] for r in records),
        max_ticks=max((r["match"]["max_ticks"] or 0) for r in records),
        residual=max(r["residual"] for r in rows),
    )
