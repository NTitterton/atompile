"""Paired simulator passes on a previously unseen panel of 16-tooth followers."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

from atompile import protected_panels as s
from atompile.fetch import digest

from . import launch_screen as old
from . import repair_series as earlier

search = old.search
encode = search.encode
PHASES = s.game.PHASES


def manifest():
    cfg = s.p.settings()
    before, omitted = earlier.manifest()
    earlier.pin(s.p.previous.PLAN, cfg["sources"][str(s.p.previous.PLAN)])
    return s.draw(before, omitted)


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
    if split not in s.OUT or (split == "initial" and picks is not None):
        raise ValueError("Unexpected submission")
    if split == "alternatives":
        if not picks or s.PICKS.is_symlink() or digest(s.PICKS) != picks:
            raise ValueError("Publish the proposals before measuring any alternatives")
        record = search.load(s.PICKS)
        if (
            record["version"] != "protected-choices-1"
            or record["rules"] != s.PIN
            or record["plan"] != pin
            or record["observed"] != digest(s.OUT["initial"])
            or record["training"] != digest(s.p.DEV)
            or record["fit"] != digest(s.p.FIT)
            or set(record["actions"]) != set(s.p.MODES)
            or any(
                set(e) != set(s.p.METHODS)
                or any(
                    len(a) != s.DRAWS
                    or not all(type(j) is int and 0 <= j < s.game.ACTIONS for j in a)
                    for a in e.values()
                )
                for e in record["actions"].values()
            )
            or record["logits"] != digest(s.PICKS.with_name(s.PICKS.name + ".gz"))
        ):
            raise ValueError("Different proposals, scores or starting reports")
    return dict(
        version="protected-trials-1",
        split=split,
        plan=pin,
        rules=s.PIN,
        proposals=picks,
        study=search.header(),
        measurement=digest(Path(__file__)),
        reader=digest(Path(s.__file__)),
    )


def path(root, split, phase, block):
    s.index(block)
    if split not in s.OUT or phase not in PHASES:
        raise ValueError("Unexpected run phase")
    target = root / split / phase
    if any(p.is_symlink() for p in (root, root / split, target)):
        raise ValueError("Unexpected destination")
    return target / f"{block:04d}.json"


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


def collect(root, split, record):
    for phase in PHASES:
        folder = root / split / phase
        if {p.name for p in folder.iterdir()} != {
            path(root, split, phase, i).name for i in s.BLOCKS
        }:
            raise ValueError("Unexpected measurement files")
    groups = []
    for i in s.BLOCKS:
        paths = [path(root, split, phase, i) for phase in PHASES]
        readings = search.load(paths[0])["readings"]
        for p in paths:
            search.src.write_once(p, encode(dict(run=record, block=i, readings=readings)), True)
        groups.append(readings)
    return groups


def summary(panel, record, groups):
    split = record["split"]
    rows = s.rows(panel, split, groups)
    draws = sum(map(len, rows))
    extra = {}
    if split == "initial":
        extra.update(
            prompts={
                name: s.game.stamp(s.prompts(panel, rows, swapped))
                for name, swapped in (("observed", False), ("swapped", True))
            },
            initial=sum(v[0].passed.bit_count() for v in rows),
        )
    count = draws * s.screen.N
    return dict(
        **record,
        drawings=draws,
        measurements=count,
        repeats=count,
        payload=hashlib.sha256(encode(groups)).hexdigest(),
        **extra,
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
