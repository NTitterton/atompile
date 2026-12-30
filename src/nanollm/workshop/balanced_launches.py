"""Store all 768 Compact Drive launches in the same schema as Gear Rims."""

from __future__ import annotations

import json

import pyarrow as pa

from atompile import balanced_motion as reader
from atompile.fetch import digest

from . import compact_drive as run
from . import rim_measurements as signals


def inputs():
    if digest(run.PLAN) != reader.PLAN or digest(run.f.CONFIG) != reader.RULES:
        raise ValueError("Different motion inputs")
    plan, rigs = run.setup()
    run.check(run.PLAN, plan)
    rows = run.drive.read(run.RAW, run.LIMIT)
    record = run.confirm(plan, reader.PLAN, rigs, rows)
    run.check(run.MOTION, record)
    return plan, rows, record


def definition(payload):
    return pa.Table.from_pylist(
        [dict(plan_json=run.PLAN.read_text(), rules_json=run.f.CONFIG.read_text(), payload=payload)]
    )


def launch_table(plan, rows):
    layouts = pa.Table.from_pylist(list(reader.layouts(plan).values()))
    return signals.launches(rows, layouts, "size")


def tables():
    plan, rows, evidence = inputs()
    yield "drive", "compact", definition(evidence["payload"])
    yield "launches", "compact", launch_table(plan, rows)


def check(db):
    report = reader.scores(db)
    plan, _, _ = reader.task(db)
    motion = json.loads(run.MOTION.read_bytes())
    graded = run.grade(
        plan, reader.PLAN, motion, digest(run.MOTION), json.loads(run.b.RESULT.read_bytes())
    )
    run.check(run.RESULT, graded)
    if report["motion"] != motion["summary"] or any(
        report[k] != graded[k] for k in ("winners", "drawings")
    ):
        raise ValueError("Different joint performance")
    gear = {k: reader.drawing(db, k) for k in reader.joint.NAMES}
    poses = set()
    for item in reader.gears.rows(db, "launches", "compact"):
        key = item["body"], item["mount"], item["opening"]
        if key in poses or item["status"] == "unseated":
            continue
        body = gear[key[0]]
        rebuilt = body.launch(item)
        if len(rebuilt["atomic_numbers"]) != len(body.mesh.driver.atoms) + len(
            body.mesh.follower.atoms
        ):
            raise ValueError("Changed seated geometry")
        poses.add(key)
    return dict(
        plan=reader.PLAN,
        payload=motion["payload"],
        starts=motion["launches"],
        steps=motion["steps"],
        poses=len(poses),
        winners=graded["winners"],
    )
