"""Measure all missing subsets with the unchanged fine-grid solver."""

from __future__ import annotations

import gzip
from pathlib import Path

from atompile import restore_symmetry as study
from atompile.fetch import digest

from . import reward_steps as run

CLI = Path("scripts/workshop/restore_symmetry.py")
d = study.d
PHASES = run.PHASES


def source(pin):
    return dict(
        plan=pin,
        protocol=study.PIN,
        study=digest(Path(study.__file__)),
        solver=run.runner.header(pin),
        runner=digest(Path(__file__)),
        scheduling=digest(Path(run.__file__)),
        traversals=digest(Path(run.fine.__file__)),
        tool=digest(CLI),
    )


def prepare(confirm, reserve):
    plan, _ = study.history()
    _, blocked = run.history.exclusions()
    if any(d.s.number(w) in blocked for w in plan["words"]):
        raise ValueError("Unbalanced subset")
    if study.PLAN.is_symlink() or study.PLAN.exists() != confirm:
        raise ValueError("Record once or confirm the registered panel")
    run.search.m.f.budget(study.PLAN.parent, reserve, d.LIMIT)
    run.search.src.write_once(study.PLAN, d.encode(plan), confirm)
    pin = digest(study.PLAN)
    print(study.PLAN, pin, plan["counts"], flush=True)


def measure(phase, pin, root, fields, workers, reserve, limit):
    plan, _ = study.locked(pin)
    if root.resolve().is_relative_to(fields.resolve()) or fields.resolve().is_relative_to(
        root.resolve()
    ):
        raise ValueError("Separate measurement and field folders")
    run.measure(phase, plan["queue"], source(pin), root, fields, workers, reserve, limit=limit)


def archive(phase, pin, root, reserve, expected=None):
    if phase not in ("record", "verify", "check") or (phase == "check") != (expected is not None):
        raise ValueError("Need the public result digest only for a check")
    if phase == "check":
        report = study.replay(expected)
        if report["plan"] != pin or any(report[k] != v for k, v in source(pin).items()):
            raise ValueError("The result uses a different source or plan")
    else:
        fresh = phase == "record"
        if any(p.is_symlink() or p.exists() == fresh for p in (study.RESULT, study.RAW)):
            raise ValueError("Use new report paths or verify both published files")
        plan, prior = study.locked(pin)
        stamp = source(pin)
        raw = run.fine.collect(root, plan["queue"], stamp)
        data = study.merge(plan, prior, raw)
        scores = study.grade(plan, data)
        body = d.encode(data)
        if len(body) > study.LIMIT:
            raise ValueError("Large subset payload")
        if fresh:
            run.search.m.f.budget(study.RESULT.parent, reserve, study.LIMIT + d.LIMIT)
            run.search.src.write_once(
                study.RAW, gzip.compress(body, compresslevel=6, mtime=0), False
            )
        tape = digest(study.RAW)
        if d.read(study.RAW, tape, study.LIMIT, packed=True) != data:
            raise ValueError("Different endpoint results")
        report = dict(
            version=study.VERSION, **stamp, payload=d.stamp(data), archive=tape, results=scores
        )
        if len(d.encode(report)) > d.LIMIT:
            raise ValueError("Large subset report")
        run.search.src.write_once(study.RESULT, d.encode(report), not fresh)
    print(study.RESULT, digest(study.RESULT), report["results"]["decision"], flush=True)
    for name in study.ROLES:
        summary = report["results"]["groups"][name]
        print(
            name,
            summary["chosen"],
            len(summary["matched"]),
            len(summary["count_only"]),
            summary["best"],
            summary["paths"]["counts"]["count"],
        )
    return report
