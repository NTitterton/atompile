"""Recover the complete capped-motor study, game and selection using the exported tables."""

import argparse
import hashlib
from pathlib import Path

import bevel_control as study
import bevel_control_package as package
import bevel_control_results as results
import check_bevel as audit
import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.snapshot import Snapshot
from nanollm.bevel import control_data as game
from nanollm.bevel import data, shafts
from nanollm.gears.tournament import fingerprint


def launches(ctx, stage, prior, table, book):
    jobs = list(study.agenda(ctx, stage, prior))
    expected = study.plan(stage, jobs, prior)
    if dict(expected, build=book["plan"]["build"]) != book["plan"]:
        raise ValueError("Wrong motor schedule")
    rows = game.decode(table, stage)
    for job, r in zip(jobs, rows, strict=True):
        _, t = job
        data.restore(r, trial=t.trial, design=t.design, motor=t.setting)
        study.checked(ctx, job, r)
    if fingerprint(rows) != book["results"]:
        raise ValueError("Changed motor measurements")
    return rows


def replay(ctx, stage, prior, rows, book, written):
    ids = study.ids(ctx, stage, prior)
    u = study.utility(np.array([r["credit"] for r in rows]).reshape(len(ids), -1, 4))
    model = study.train(ctx[0], u) if stage == "train" else study.choose(ctx, u, prior)
    reproduced = dict(
        protocol=study.PIN,
        stage=stage,
        sources=study.sources(),
        archive=book["archive"],
        previous=fingerprint(prior),
        **model,
    )
    if not study.play.same(reproduced, written):
        raise ValueError("Mismatched decision")


def verify_game(db, ref):
    g = game.MotorGame(*game.training(db))
    p, q = g.self_play()
    for v, actual in [(p, ref["designer"]), (q, ref["tester"])]:
        np.testing.assert_allclose(v, actual, atol=1e-10, rtol=0)
    for key, value in g.bounds(p, q).items():
        if abs(value - ref["curve"][-1][key]) > 1e-10:
            raise ValueError("Wrong average strategies")


def check(folder, sha):
    receipt = verify(folder, sha256=sha)
    db = Snapshot(folder, sha256=sha)
    src = folder / "provenance"
    if any(digest(src / k) != digest(v) for k, v in package.PAGES.items()):
        raise ValueError("Different drawing or solver")
    ctx = study.settings()
    templates = package.templates(ctx)
    templates["supports", "train"] = shafts.table(shafts.load())
    counts = {}
    for (key, stage), values in templates.items():
        if not values.equals(audit.table(db, key, stage)):
            raise ValueError("Different geometry, controls or installation set")
        counts.setdefault(key, {})[stage] = len(values)
    records = study.records.read(src / "sources.json")
    paths = set()
    all_rows = {}
    prior = None
    hashes = {}
    drawing = data.Drawing(db)
    counts["launches"] = {}
    for stage in study.STAGES:
        book = records[stage]
        rows = launches(ctx, stage, prior, audit.table(db, "launches", stage), book)
        counts["launches"][stage] = len(rows)
        for r in (rows[0], rows[len(rows) // 2], rows[-1]):
            audit.check_pose(drawing, r)
        for row in rows:
            path = data.path_id(row)
            if path in paths:
                raise ValueError("Repeated physical launch across schedules")
            paths.add(path)
        hashes[stage] = dict(table=book["archive"], measurements=book["results"])
        if stage in study.STAGES[:2]:
            local = src / study.choice_path(stage).name
            choice = study.records.read(local)
            replay(ctx, stage, prior, rows, book, choice)
            hashes[stage]["decision"] = digest(local)
            prior = choice
            if stage == "train":
                verify_game(db, choice)
        else:
            all_rows[stage] = rows
    if db.counts != counts or set(records) != set(study.STAGES):
        raise ValueError("Inconsistent counts")
    if records["test"]["plan"]["build"] != records["duration"]["plan"]["build"]:
        raise ValueError("Different build for continuation")
    metrics, table = results.evaluate(ctx, prior["roles"], all_rows)
    saved = study.records.read(src / "outcomes.json")
    if (
        saved["records"] != hashes
        or saved["table"] != hashlib.sha256(table).hexdigest()
        or metrics["continuation"] != records["duration"]["continuation"]
        or not study.play.same(metrics, {k: saved[k] for k in metrics})
    ):
        raise ValueError("Reconstructed scores differ")
    return dict(
        **receipt,
        paths=len(paths),
        training=counts["launches"]["train"],
        roles=prior["roles"],
        table=saved["table"],
        protocol=study.PIN,
        sources=digest(src / "sources.json"),
        command=digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = check(a.folder, a.sha256)
    if a.out:
        if a.out.exists() or a.out.is_symlink():
            raise FileExistsError("Choose a fresh audit path")
        atomic_json(a.out, result)
    print(result)
