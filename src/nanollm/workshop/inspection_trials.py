"""Collect two simulation passes with initial observations kept apart from answers."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

from atompile import inspection_panels as s
from atompile.fetch import digest

from . import protected_trials as reference

old = reference.old
search = reference.search
PHASES = reference.PHASES
encode = reference.encode
path = reference.path
collect = reference.collect


def manifest():
    s.p.settings()
    before, omitted = reference.earlier.manifest()
    return s.draw(before, omitted, search.load(s.prior.PLAN))


def prepare(verify):
    if s.PLAN.is_symlink() or s.PLAN.exists() != verify:
        raise ValueError("Choose an empty output path or validate the published plan")
    panel = manifest()
    search.src.write_once(s.PLAN, encode(panel), verify)
    print(s.PLAN, digest(s.PLAN), panel["rejected"], flush=True)


def locked(pin):
    if s.PLAN.is_symlink() or digest(s.PLAN) != pin:
        raise ValueError("Need the published plan")
    panel = search.load(s.PLAN)
    if encode(panel) != encode(manifest()):
        raise ValueError("Different validation drawings")
    return panel


def identity(split, pin, picks):
    if split not in s.OUT or split == "initial" and picks is not None:
        raise ValueError("Unexpected submission")
    if split == "alternatives":
        if not picks or not s.PICKS.is_file() or s.PICKS.is_symlink() or digest(s.PICKS) != picks:
            raise ValueError("Lock every challenge and repair before measuring the candidates")
        from atompile import inspection_choices as decisions

        decisions.verify_picks(pin, picks)
    return dict(
        version="inspection-measurements-1",
        split=split,
        plan=pin,
        protocol=s.PIN,
        picks=picks,
        study=search.header(),
        measurement=digest(Path(__file__)),
        reader=digest(Path(s.__file__)),
    )


def run(args):
    root, split, phase = args.root, args.split, args.phase
    if (
        args.fields.is_symlink()
        or root.resolve().is_relative_to(args.fields.resolve())
        or args.fields.resolve().is_relative_to(root.resolve())
        or not 0 <= args.start < args.end <= len(s.BLOCKS)
        or type(args.workers) is not int
        or not 1 <= args.workers <= 10
    ):
        raise ValueError("Separate the cache and output, and choose valid resource limits")
    reverse = phase == "repeat"
    todo = list(range(args.start, args.end))[:: -1 if reverse else 1]
    record = identity(split, args.plan, args.picks)
    panel = locked(args.plan)
    if reverse and any(not path(root, split, "measure", j).is_file() for j in todo):
        raise ValueError("Measure a block before repeating it")
    path(root, split, phase, todo[0]).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, args.reserve_gb, 4 * s.LIMIT)
    cfg = old.settings()
    controls = search.controls(search.inputs()[1])
    source = search.src.load(cfg["fields"], args.fields)
    search.sim.native()
    search.x.reference()
    fields = search.x.reduce_fields(source, *cfg["grid"][:2])
    for count, i in enumerate(todo, 1):
        out = path(root, split, phase, i)
        words = s.jobs(panel, split, i)
        if out.exists():
            data = search.load(out)["readings"]
        else:
            data = search.batch(1, words, fields, args.workers, controls, reverse)
        old.read_sets(words, data)
        payload = encode(dict(run=record, block=i, readings=data))
        if reverse:
            search.src.write_once(path(root, split, "measure", i), payload, True)
        search.m.f.budget(root, args.reserve_gb, 4 * s.LIMIT)
        search.src.write_once(out, payload, False)
        print(phase, split, count, "of", len(todo), "block", i, len(words), "drawings", flush=True)


def summary(panel, record, groups):
    split = record["split"]
    rows = s.rows(panel, split, groups)
    draws = sum(map(len, rows))
    count = draws * s.screen.N
    if split == "initial" and any(not v[0].passed for v in rows):
        raise ValueError(
            "An original has no eligible launch. Report the question and keep the panel unchanged."
        )
    return dict(
        **record,
        drawings=draws,
        measurements=count,
        repeats=count,
        payload=hashlib.sha256(encode(groups)).hexdigest(),
        passed=sum(q.passed.bit_count() for v in rows for q in v),
        reserve=sum(q.reserve.bit_count() for v in rows for q in v),
    ), rows


def archive(split, pin, picks, mode, root=None, reserve=10):
    if mode not in ("record", "verify", "check"):
        raise ValueError("Unknown archive operation")
    record = identity(split, pin, picks)
    out = s.OUT[split]
    tape = out.with_name(out.name + ".gz")
    recording = mode == "record"
    if recording and any(p.is_symlink() or p.exists() for p in (out, tape)):
        raise ValueError("Record to an empty location")
    panel = locked(pin)
    groups = search.raw(tape, s.LIMIT) if mode == "check" else collect(root, split, record)
    result, rows = summary(panel, record, groups)
    if recording:
        body = encode(groups)
        if len(body) > s.LIMIT:
            raise ValueError("Large trial archive")
        search.m.f.budget(out.parent, reserve, 2 * s.LIMIT)
        search.src.write_once(tape, gzip.compress(body, mtime=0), False)
    if search.raw(tape, s.LIMIT) != groups:
        raise ValueError("Different raw measurements")
    doc = dict(**result, archive=digest(tape))
    search.src.write_once(out, encode(doc), not recording)
    print(out, digest(out), doc["measurements"], flush=True)
    return panel, doc, rows
