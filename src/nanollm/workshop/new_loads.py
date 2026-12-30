"""Exhaustive, replicated sector measurements. Publication requires nominations first."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from atompile.fetch import digest

from . import exchange_jobs as jobs
from . import new_wheels as w

t, a = w.t, w.a
REPORT = Path("reports/new-loads.json")
TABLE = Path("reports/new-loads.json.gz")
VOTES = Path("reports/bounded-choices.json")
NEEDED = list(range(a.MOVES))


def identity(plan):
    return dict(plan=plan, rules=a.RULES, engine=digest(Path(__file__)), jobs=jobs.sources())


def requests(plan):
    parents, rows = w.frozen(plan)
    if len(parents) != 96 or any(len(r["pairs"]) != a.MOVES for r in rows):
        raise ValueError("Unexpected inventory")
    return [(p, a.geometry(r), dict(required=NEEDED)) for p, r in zip(parents, rows, strict=True)]


def measure(plan, mode, root, reserve, workers):
    if mode not in ("record", "repeat"):
        raise ValueError("Unexpected order")
    work = requests(plan)
    # Earlier generate orders jobs stably from longest to shortest. All have 20 moves here.
    if mode == "repeat":
        work.reverse()
    jobs.generate(work, t.fingerprint(identity(plan)), root, "test", mode, reserve, workers)


def validation(job, tag, sample):
    parent, row, settings = job
    info = sample["details"]
    values = sample["gains"]
    if (
        len(values) != a.MOVES
        or any(
            len(v) != 16 or any(type(x) is not int or abs(x) >= 2**62 for x in v) for v in values
        )
        or info["rebuilt"] != NEEDED
        or info["repeated_controls"]
        or info["id"] != parent["id"]
    ):
        raise ValueError("Omitted a direct response")
    raw = jobs.encode(tag, info, np.array(values, dtype="<i8"))
    details, gains = jobs.decode(raw, tag, row, settings)
    if set(sample) != {"details", "gains"} or info != details:
        raise ValueError("Changed details")
    return hashlib.sha256(raw).hexdigest(), gains


def check_votes(plan, picks):
    if (
        VOTES.is_symlink()
        or digest(VOTES) != picks
        or json.loads(VOTES.read_bytes())["plan"] != plan
    ):
        raise ValueError("Require sealed nominations for the same wheels")


def records(plan, picks, root):
    check_votes(plan, picks)
    tasks = requests(plan)
    source = identity(plan)
    tag = t.fingerprint(source)
    records, measurements = jobs.collect(tasks, tag, root, "test", True)
    values = []
    for job, line, expected in zip(tasks, records["rows"], measurements, strict=True):
        raw = jobs.raw_file(jobs.filename(root, "test", "record", job[1]))
        info, gains = jobs.decode(raw, tag, job[1], job[2])
        new = dict(details=info, gains=gains.tolist())
        pin, read = validation(job, tag, new)
        if pin != line["sha256"] or not np.array_equal(read, expected):
            raise ValueError("Changed table")
        values.append(new)
    raw = t.canonical(values)
    if len(raw) > w.cp.LIMIT:
        raise ValueError("Exceeded table size")
    summary = dict(**source, picks=picks, geometry=t.fingerprint(values), bytes=len(raw), **records)
    return summary, gzip.compress(raw, compresslevel=6, mtime=0)


def measured(plan, picks, pin):
    check_votes(plan, picks)
    if REPORT.is_symlink() or digest(REPORT) != pin:
        raise ValueError("Changed response record")
    data = json.loads(REPORT.read_bytes())
    source = identity(plan)
    if data["picks"] != picks or any(data[k] != v for k, v in source.items()):
        raise ValueError("Changed measurement protocol")
    values = w.unpack(TABLE, data)
    tag = t.fingerprint(source)
    scores = []
    for item, job, line in zip(values, requests(plan), data["rows"], strict=True):
        key, gains = validation(job, tag, item)
        if key != line["sha256"] or line["id"] != job[0]["id"]:
            raise ValueError("Different source table")
        scores.append(gains)
    return np.stack(scores)
