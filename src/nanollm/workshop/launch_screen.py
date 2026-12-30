"""Record a complete neighborhood only on the permitted side of the prediction lock."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import numpy as np

from atompile import launch_repair as game
from atompile.fetch import digest

from . import motion_search as search

encode = search.encode
rules = game.screen
RULE = Path("configs/launch-repair.json")
PIN = "99f4de3589c384bfd2510bef5e114bcb81ce4371305fd76c2c349af4a5c227ed"
PLAN = Path("reports/launch-repair-plan.json")
OUT = {
    "inputs": Path("reports/launch-training.json"),
    "answers": Path("reports/launch-transfer.json"),
}
PICKS = Path("reports/launch-picks.json")
LIMIT = 7_000_000
WIDTH = 8


def settings():
    cfg = search.load(RULE)
    if (
        digest(RULE) != PIN
        or cfg["version"] != "launch-repair-1"
        or cfg["grid"] != [2, 2, game.STEP]
        or cfg["train"] != game.TRAIN
        or cfg["test"] != game.NEW
        or cfg["seed"] != game.SEED
        or cfg["actions"] != game.ACTIONS
        or cfg["attempts"] != game.G
        or cfg["fields"] != digest(search.src.REPORT)
        or cfg["protocol"] != digest(search.OUT)
        or cfg["forbid_distance"] != 2
        or cfg["position_mask"] != rules.N
    ):
        raise ValueError("Changed launch task")
    return cfg


def manifest():
    cfg = settings()
    search.selections(cfg["protocol"])
    old = search.load(search.OUT)
    data = search.raw(search.TAPE, search.LIMIT)
    earlier = [w for row in data[: rules.ROUNDS + 1] for w, _ in row]
    familiar = sorted(old["controls"] + list(old["drawings"]) + ["0123" * 4])
    if familiar != cfg["example"] or old["trace"] != digest(search.TAPE):
        raise ValueError("Changed comparison examples or search")
    plan = game.draw(earlier, search.previous.excluded(), familiar)
    return dict(
        version="launch-repair-plan-1",
        rules=PIN,
        population=old["trace"],
        process=digest(Path(game.__file__)),
        **plan,
    )


def plan(verify):
    if not verify and (PLAN.exists() or PLAN.is_symlink()):
        raise ValueError("Use a fresh split plan")
    panel = manifest()
    search.src.write_once(PLAN, encode(panel), verify)
    print(PLAN, digest(PLAN), panel["rejected"], flush=True)


def locked(pin):
    if digest(PLAN) != pin:
        raise ValueError("Wrong split")
    document = search.load(PLAN)
    if encode(document) != encode(manifest()):
        raise ValueError("Different launch drafts or ordering")
    return document


def identity(split, pin, proposals):
    if split not in OUT or (split == "answers") != bool(proposals):
        raise ValueError("Require the published proposals only for evaluation")
    if split == "answers":
        if digest(PICKS) != proposals:
            raise ValueError("Different committed picks")
        picks = search.load(PICKS)
        if (
            picks["version"] != "launch-picks-1"
            or picks["rules"] != PIN
            or picks["plan"] != pin
            or picks["inputs"] != digest(OUT["inputs"])
        ):
            raise ValueError("Changed selection inputs")
    return dict(
        version="launch-screen-1",
        split=split,
        plan=pin,
        rules=PIN,
        proposals=proposals,
        study=search.header(),
        measurement=digest(Path(__file__)),
    )


def blocks(split):
    if split not in OUT:
        raise ValueError("Unknown measurement stage")
    return range(0 if split == "inputs" else game.TRAIN // WIDTH, game.TOTAL // WIDTH)


def questions(split, index):
    if type(index) is not int or index not in blocks(split):
        raise ValueError("Invalid measurement block")
    return range(index * WIDTH, (index + 1) * WIDTH)


def jobs(plan, split, index):
    todo = []
    for i in questions(split, index):
        words = game.edits(game.draft(plan, i))
        todo.extend(words[k] for k in game.trials(split, i))
    return todo


def read_sets(expected, data):
    if len(data) != len(expected):
        raise ValueError("Missing launch results")
    out = []
    for name, row in zip(expected, data, strict=True):
        if not isinstance(row, list) or len(row) != 2 or name != row[0]:
            raise ValueError("Changed action order")
        out.append(rules.Outcome.unpack(row[1]))
    return out


def path(root, split, phase, index):
    questions(split, index)
    target = root / split / phase
    if phase not in game.PHASES or any(p.is_symlink() for p in (root, root / split, target)):
        raise ValueError("Invalid launch path")
    return target / f"{index:04d}.json"


def run(args):
    split = args.split
    allowed = blocks(split)
    if not allowed.start <= args.start < args.end <= allowed.stop:
        raise ValueError("Wrong block range")
    root = args.root
    if (
        args.fields.is_symlink()
        or root.resolve() == args.fields.resolve()
        or args.fields.resolve() in root.resolve().parents
        or root.resolve() in args.fields.resolve().parents
    ):
        raise ValueError("Separate output and contact fields")
    reverse = args.phase == "repeat"
    todo = list(range(args.start, args.end))
    if reverse:
        todo.reverse()
    record = identity(split, args.plan, args.picks)
    panel = locked(args.plan)
    dest = path(root, split, args.phase, todo[0])
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    search.m.f.budget(root, args.reserve_gb, 4 * LIMIT)
    if reverse and any(not path(root, split, "measure", j).is_file() for j in todo):
        raise ValueError("Measure first")
    cfg = settings()
    previous = search.controls(search.inputs()[1])
    source = search.src.load(cfg["fields"], args.fields)
    search.sim.native()
    search.x.reference()
    fields = search.x.reduce_fields(source, *cfg["grid"][:2])
    for count, i in enumerate(todo, 1):
        out = path(root, split, args.phase, i)
        words = jobs(panel, split, i)
        if out.exists():
            data = search.load(out)["readings"]
        else:
            data = search.batch(1, words, fields, args.workers, previous, reverse)
        read_sets(words, data)
        saved = encode(dict(run=record, block=i, readings=data))
        if reverse:
            search.src.write_once(path(root, split, "measure", i), saved, True)
        search.m.f.budget(root, args.reserve_gb, 4 * LIMIT)
        search.src.write_once(out, saved, False)
        print(
            args.phase,
            split,
            count,
            "of",
            len(todo),
            "block",
            i,
            len(words),
            "drawings",
            flush=True,
        )


def collect(root, split, record, panel):
    expected = set(blocks(split))
    for phase in game.PHASES:
        folder = root / split / phase
        if {p.name for p in folder.iterdir()} != {
            path(root, split, phase, i).name for i in expected
        }:
            raise ValueError("Missing or unexpected measurement blocks")
    data = []
    for i in sorted(expected):
        paths = [path(root, split, phase, i) for phase in game.PHASES]
        rows = search.load(paths[0])["readings"]
        read_sets(jobs(panel, split, i), rows)
        for p in paths:
            search.src.write_once(p, encode(dict(run=record, block=i, readings=rows)), True)
        data.append(rows)
    return data


def parse(panel, split, groups):
    answers = {}
    seen = {}
    for block, rows in zip(blocks(split), groups, strict=True):
        names = jobs(panel, split, block)
        results = read_sets(names, rows)
        for name, r in zip(names, results, strict=True):
            if r != seen.setdefault(name, r):
                raise ValueError("Conflicting duplicate measurement")
        pos = 0
        for i in questions(split, block):
            end = pos + len(game.trials(split, i))
            answers[i] = results[pos:end]
            pos = end
        if pos != len(rows):
            raise ValueError("Incomplete block")
    return answers


def summary(record, panel, groups):
    split = record["split"]
    rows = parse(panel, split, groups)
    total = sum(map(len, rows.values()))
    if total != {"inputs": 25232, "answers": 6912}[split]:
        raise ValueError("Wrong simulation budget")
    facts = {}
    if split == "inputs":
        data = [rows[i] for i in game.panel_ids("train")]
        delta = np.stack([game.changes(x) for x in data])
        labels = [game.teacher(x) for x in data]
        gains = np.maximum(0, delta.sum(axis=2))
        if not np.array_equal(gains.max(1), gains[np.arange(game.TRAIN), labels]):
            raise ValueError("Supervision misses a stronger repair")
        table = game.prior(panel["train"], delta)
        facts.update(
            teacher=labels,
            table=table,
            training=dict(
                initial=sum(x[0].passed.bit_count() for x in data),
                possible=int(gains.max(1).sum()),
                improvable=int((gains.max(1) > 0).sum()),
                beneficial=int((gains > 0).sum()),
                all=int(gains.sum()),
            ),
            prompts={
                part: game.stamp(
                    [game.prompt(game.draft(panel, i), rows[i][0]) for i in game.panel_ids(part)]
                )
                for part in game.PARTS
            },
        )
    return dict(
        **record,
        measurements=total * rules.N,
        repeats=total * rules.N,
        payload=hashlib.sha256(encode(groups)).hexdigest(),
        **facts,
    ), rows


def archive(split, pin, proposals, mode, root=None, reserve=10):
    if mode not in ("record", "verify", "check"):
        raise ValueError("Unknown launch audit")
    record = identity(split, pin, proposals)
    out = OUT[split]
    tape = out.with_name(out.name + ".gz")
    recording = mode == "record"
    if recording and any(p.exists() or p.is_symlink() for p in (out, tape)):
        raise ValueError("Record to fresh paths")
    panel = locked(pin)
    groups = search.raw(tape, LIMIT) if mode == "check" else collect(root, split, record, panel)
    report, rows = summary(record, panel, groups)
    if recording:
        body = encode(groups)
        if len(body) > LIMIT:
            raise ValueError("Oversized launch archive")
        search.m.f.budget(out.parent, reserve, LIMIT * 2)
        search.src.write_once(tape, gzip.compress(body, mtime=0), False)
    if search.raw(tape, LIMIT) != groups:
        raise ValueError("Substituted observations")
    doc = dict(**report, archive=digest(tape))
    search.src.write_once(out, encode(doc), not recording)
    print(out, digest(out), doc["measurements"], flush=True)
    return panel, doc, rows
