"""Recover mounting decisions and first violations from verified training records."""

from __future__ import annotations

import json
from pathlib import Path

from atompile import mounting_labels as learn
from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import league

from . import mounting_repeats as study
from . import shim_archive as archive
from . import shims


def inspections(name, i, record):
    if study.mode(name)["pitches"] != 48:
        return
    for j, (group, obs) in enumerate(zip(record["data"], record["observations"], strict=True)):
        for k, (row, extra) in enumerate(zip(group["torque"], obs, strict=True)):
            early, late = study.speeds(row, extra)
            yield dict(
                id=f"{name}.{i:04d}",
                candidate=j,
                case=archive.archive.CASES[k],
                status=row["status"],
                requested_steps=row["requested_steps"],
                steps=row["steps"],
                angles=None if extra is None else extra["angles"],
                early=early,
                late=late,
                **{f"first_{key}": None if extra is None else extra[key] for key in study.LIMITS},
            )


def describe(rows):
    complete = [r for r in rows if r["early"] is not None and r["late"] is not None]

    def ok(v):
        return 0.9 <= v <= 1.1

    crossings = {}
    for key in study.LIMITS:
        early = late = 0
        for item in rows:
            step = item["first_" + key]
            if step is not None:
                if 3 * step <= item["requested_steps"]:
                    early += 1
                else:
                    late += 1
        crossings[key] = dict(through_16=early, after_16=late)
    return dict(
        physical=len(rows),
        unseated=sum(r["status"] == "unseated" for r in rows),
        first_window=sum(r["early"] is not None for r in rows),
        both=len(complete),
        both_in=sum(ok(r["early"]) and ok(r["late"]) for r in complete),
        both_out=sum(not ok(r["early"]) and not ok(r["late"]) for r in complete),
        recovered=sum(not ok(r["early"]) and ok(r["late"]) for r in complete),
        lost=sum(ok(r["early"]) and not ok(r["late"]) for r in complete),
        first_crossings=crossings,
    )


def verify_comparison():
    cfg = study.settings()
    if (
        {p: len(study.indices(p)) for p in (*study.EARLIER, *study.NEW)} != learn.SIZES
        or cfg["comparisons"] != [list(pair) for pair in learn.CONTRASTS]
        or cfg["bootstrap"]
        != {
            "seed": 2731510,
            "draws": 8192,
            "percentiles": [5, 95],
            "unit": "whole training installation including every mounting and launch",
        }
    ):
        raise ValueError("Changed grouping or inference")


def collect(*, source=shims.ROOT, root=study.ROOT, emit=None):
    verify_comparison()
    games, observations = [], []

    def add(name, i, site, record, labels):
        games.append(archive.game_row(name, i, site, labels))
        if name in ("long", "deep"):
            observations.extend(inspections(name, i, record))
        if emit is not None:
            emit(name, i, site, record)

    def prior(name, index, site, data):
        if name != "resolution":
            raise ValueError("Unexpected source")
        for stage in study.EARLIER:
            record = league.restore(source / stage / study.filename(index))
            if stage == name and record["data"] != data:
                raise ValueError("Unpaired measurements")
            labels = shims.read_site(site, study.mode(stage), record["data"])
            add(stage, index, site, record, labels)

    study.training_inputs(source)
    report, _ = study.original.run(source, emit=prior)
    if report != json.loads(study.original.REPORT.read_bytes()):
        raise ValueError("Could not recover the original training diagnostic")
    checks = {name: study.run(name, root=root, source=source, emit=add) for name in study.NEW}
    panels = learn.organize(games)
    targets = list(learn.labels(panels))
    expected = {"long": 1512, "deep": 1512}
    windows = {
        name: describe([r for r in observations if r["id"].startswith(name + ".")])
        for name in expected
    }
    if {k: w["physical"] for k, w in windows.items()} != expected or len(targets) != 128:
        raise ValueError("Wrong paired training counts")
    result = dict(
        protocol=study.PIN,
        source=study.settings()["source"],
        module=digest(Path(__file__)),
        reader=digest(Path(learn.__file__)),
        fingerprints=dict(
            games=fingerprint(games), labels=fingerprint(targets), windows=fingerprint(observations)
        ),
        runs=checks,
        windows=windows,
        **learn.aggregate(panels),
    )
    return result, games, targets, observations
