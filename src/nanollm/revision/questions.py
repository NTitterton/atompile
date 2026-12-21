"""Prospective splits and the independent short-screen teaching policy."""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from atompile.curriculum import examples, write
from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.gears import bank, kinetic, moving, transfer
from nanollm.posttrain.arena import GEAR_ACTIONS
from nanollm.posttrain.moving_arena import MovingBrief

from .episode import State

CONFIG = Path("configs/revision.json")
ORIGINAL = Path(".local/trial/drive")
ROOT = Path("runs/revision")
QUESTIONS = ROOT / "questions"
VERSION = "drive-revision-v1"
EXPECTED = dict(train=960, play=960, validation=192, test=320)
STEPS = range(1, 5)


def read(file):
    return json.loads(file.read_bytes())


def settings():
    spec = read(CONFIG)
    t = spec["test"]
    if (
        spec["version"] != VERSION
        or spec["budget"] != 5
        or spec["trajectory"]["play_per_pair"] != 480
        or t["per_cell"] != len(set(t["supports"])) * len(kinetic.GOALS)
        or t["per_cell"] != 24
        or t["full_per_cell"] != 3
    ):
        raise ValueError("Unexpected revision recipe")
    return spec


def original_path(role):
    return ORIGINAL / (role + ".parquet")


def originals(role, *, check=False):
    path = original_path(role)
    info = read(path.with_suffix(".json"))
    split = "train" if role == "play" else role
    if (
        info["role"] != role
        or info["task"] != "drive"
        or info["split"] != split
        or info["sha256"] != digest(path)
    ):
        raise ValueError("Drive inputs changed")
    rows = list(examples([path]))
    if (
        len(rows) != info["count"]
        or Counter(r.object for r in rows) != {k: EXPECTED[role] for k in bank.GEARS[split]}
        or len(set(r.id for r in rows)) != len(rows)
        or any(
            r.task != "drive"
            or r.split != split
            or r.group != "mesh/" + r.object
            or r.actions != GEAR_ACTIONS
            for r in rows
        )
    ):
        raise ValueError("Different panel of drive inputs")
    for mesh in bank.GEARS[split]:
        for k in kinetic.CLOCKS:
            file = moving.OUT / split / f"{mesh}-k{k}.parquet"
            if digest(file) != info["input_hashes"][file.name]:
                raise ValueError("Original stress tables changed")
    if check:
        for r in rows:
            if r != MovingBrief(**json.loads(r.details)).example():
                raise ValueError("Original prompt changed")
    return rows


def pick_play(rows, cfg):
    limit = cfg["trajectory"]["play_per_pair"]
    groups = defaultdict(list)
    for ex in rows:
        groups[ex.object].append(ex)
    if any(len(group) < limit for group in groups.values()):
        raise ValueError("Too few league inputs")
    return [
        row
        for key in sorted(groups)
        for row in sorted(groups[key], key=lambda ex: seed(f"{cfg['seed']}/league/{ex.id}"))[:limit]
    ]


def visible(ex, cfg):
    return (
        random.Random(seed(f"{cfg['seed']}/feedback/{ex.id}")).random()
        >= cfg["trajectory"]["blind_fraction"]
    )


def history(ex, ranking, cfg):
    if len(ranking) != 5 or len(set(ranking)) != 5 or not set(ranking) <= set(ex.actions):
        raise ValueError("Expected five unique legal placements")
    rng = random.Random(seed(f"{cfg['seed']}/source/{ex.id}"))
    t = cfg["trajectory"]
    choice = rng.random()
    if ex.split == "validation" or choice < t["parent_fraction"]:
        return "parent", tuple(ranking[:4])
    if choice < t["parent_fraction"] + t["perturbed_fraction"]:
        rest = [a for a in ex.actions if a != ranking[0]]
        return "perturbed", (ranking[0], *rng.sample(rest, 3))
    return "uniform", tuple(rng.sample(ex.actions, 4))


def supervised(rows, rankings, cfg, counts):
    if set(rankings) != {r.id for r in rows}:
        raise ValueError("Incomplete parent predictions")
    for ex in rows:
        kind, sequence = history(ex, rankings[ex.id], cfg)
        shown = ex.split == "validation" or visible(ex, cfg)
        counts[kind, shown] += 1
        game = MovingBrief(**json.loads(ex.details)).payoffs()
        for step in STEPS:
            yield State(ex, sequence[:step], shown).example(game)


def cell(b):
    return b.mesh, b.load, int(b.pitch)


def grid(b):
    return b.start, b.stride, b.axial_start, b.axial_stride


def available():
    return [
        (x, s, y, d)
        for s in (2, 3, 4)
        for d in (1, 2)
        for x in range(1, 24 - 4 * s)
        for y in range(1, 12 - 4 * d)
    ]


def additional(old, cfg):
    """Draw distinct physical grids within duties, even across support or goal changes."""
    occupied = defaultdict(set)
    for brief in old:
        occupied[cell(brief)].add(grid(brief))
    space = available()
    settings = cfg["test"]
    for mesh, load, speed in itertools.product(bank.GEARS["test"], kinetic.DUTY, moving.SPEEDS):
        pitch = int(speed)
        key = (mesh, load, pitch)
        rng = random.Random(seed(f"{cfg['seed']}/followup/{mesh}/{load}/{pitch}"))
        allowed = [a for a in space if a not in occupied[key]]
        combinations = list(itertools.product(settings["supports"], kinetic.GOALS))
        rng.shuffle(combinations)
        for (x, s, y, d), (support, goal) in zip(
            rng.sample(allowed, settings["per_cell"]), combinations, strict=True
        ):
            yield MovingBrief(mesh, x, s, y, d, load, pitch, support, goal)


def store_rows(file, records):
    """Never replace an active cache's input. Compare a replay at the Example level."""
    if not file.exists():
        write(records, file)
    elif any(a != b for a, b in itertools.zip_longest(records, examples([file]))):
        raise ValueError(f"Different contents in {file}")
    return digest(file)


def store_json(file, data):
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(file, data)
    if read(file) != data:
        raise ValueError(f"Different receipt {file}")
    return digest(file)


def prepare_fit(cfg):
    rank = ROOT / "parent"
    inputs = read(rank / "receipt.json")
    result = {}
    for role in ("train", "validation", "play"):
        path = rank / (role + ".json")
        if inputs["rankings"][role] != digest(path) or inputs["data"][role] != digest(
            original_path(role)
        ):
            raise ValueError("Different parent ranking inputs")
        parents = originals(role, check=True)
        if role == "play":
            parents = pick_play(parents, cfg)
        rankings = read(path)
        if role == "play":
            records = [State(r, (rankings[r.id][0],), visible(r, cfg)).example() for r in parents]
            file = QUESTIONS / "play-1.parquet"
            counts = Counter(("opening", visible(r, cfg)) for r in parents)
        else:
            counts = Counter()
            records = list(supervised(parents, rankings, cfg, counts))
            file = QUESTIONS / (role + ".parquet")
        if len({r.id for r in records}) != len(records):
            raise ValueError("Duplicate revision questions")
        result[role] = dict(
            file=file.name,
            sha256=store_rows(file, records),
            rows=len(records),
            trajectories={
                f"{kind}/{'visible' if seen else 'blind'}": n
                for (kind, seen), n in sorted(counts.items())
            },
        )
        print(role, result[role], flush=True)
    store_json(
        QUESTIONS / "fit.json",
        dict(parent=digest(rank / "receipt.json"), config=digest(CONFIG), inputs=result),
    )


def prepare_test(cfg, lock):
    if not lock.is_file():
        raise ValueError("Lock revision checkpoints before creating held-out requests")
    old = originals("test", check=True)
    briefs = [MovingBrief(**json.loads(r.details)) for r in old]
    new = list(additional(briefs, cfg))
    rows = [b.example() for b in new]
    selected = list(transfer.select(rows, cfg["test"]["full_per_cell"]))
    sha = store_rows(QUESTIONS / "test.parquet", rows)
    store_json(
        QUESTIONS / "test.json",
        dict(
            config=digest(CONFIG),
            lock=digest(lock),
            original=digest(original_path("test")),
            rows=len(rows),
            sha256=sha,
            cycles=[dict(id=r.id, order=i) for i, r in selected],
        ),
    )
    return rows
