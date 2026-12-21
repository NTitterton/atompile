"""Deterministic machine briefs with independent families and nominal operating points."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from atompile.curriculum import write
from atompile.fetch import atomic_json, digest
from atompile.tasks import seed
from nanollm.catalog import shafts, split_for
from nanollm.gears.bank import GEARS, LOADS

from .arena import GOALS, BearingBrief, GearBrief, measured
from .text import MODELS, Encoding

CONFIG = Path("configs/comparison.json")


def draw_gear(rng: random.Random, mesh: str):
    step = rng.choice([2, 3, 4])
    axial_step = rng.choice([1, 2])
    err = rng.choice([1, 2])
    axial_err = rng.choice([1, 2])
    return GearBrief(
        mesh=mesh,
        start=rng.randint(err, 24 - 4 * step - err),
        stride=step,
        axial_start=rng.randint(axial_err, 12 - 4 * axial_step - axial_err),
        axial_stride=axial_step,
        load=rng.choice([-1, 1]) * rng.choice(LOADS[1:-1]),
        support=rng.randint(1, 10),
        goal=rng.choice(GOALS),
        radial_error=err,
        axial_error=axial_err,
    )


def draw_bearing(rng: random.Random, shaft: str):
    return BearingBrief(
        shaft=shaft,
        load_tenths=rng.randint(5, 90),
        mass_weight=rng.randint(1, 40),
        overload_percent=rng.choice([10, 15, 20, 25, 30, 40, 50]),
    )


def operating_point(brief):
    # The nominal teacher ignores overload and tolerances. Prevent duplicates
    # with a different stress request from crossing between supervision and play.
    body = asdict(brief)
    for key in ("overload_percent", "radial_error", "axial_error"):
        body.pop(key, None)
    return json.dumps(body, sort_keys=True)


def draw(role, task, obj, count, namespace):
    make = {"gear": draw_gear, "bearing": draw_bearing}[task]
    rng = random.Random(seed(f"{namespace}/{role}/{task}/{obj}"))
    seen = set()
    for _ in range(count * 50):
        brief = make(rng, obj)
        key = operating_point(brief)
        if role in ("train", "play") and (seed("reserved/" + key) % 2 == 0) != (role == "play"):
            continue
        if key in seen:
            continue
        seen.add(key)
        yield brief
        if len(seen) == count:
            return
    raise ValueError(f"Ran out of different briefs for {obj}")


def freeze(role, tasks, dest, config=CONFIG):
    plan = json.loads(config.read_text())
    split = "train" if role == "play" else role
    for task in tasks:
        items = []
        objects = (
            GEARS[split]
            if task == "gear"
            else [shaft.key for shaft in shafts() if split_for(shaft) == split]
        )
        for name in objects:
            n = plan["samples_per_group"][role][task]
            table = measured(name) if task == "gear" else None
            for brief in draw(role, task, name, n, plan["version"]):
                ex = brief.example(table) if task == "gear" else brief.example()
                if ex.split != split:
                    raise ValueError("Crossed machine families")
                items.append(ex)
        if len({ex.id for ex in items}) != len(items):
            raise ValueError("Duplicate machine input")
        items.sort(key=lambda ex: seed("order/" + ex.id))
        path = dest / task / (role + ".parquet")
        write(items, path)
        tokens = {}
        for name in MODELS:
            codec = Encoding(name)
            counts = [len(codec.prompt(example.prompt)) for example in items]
            for move in {a for example in items for a in example.actions}:
                codec.single(move)
            tokens[name] = dict(total=sum(counts), maximum=max(counts))
        report = dict(
            protocol=digest(config),
            role=role,
            split=split,
            task=task,
            count=len(items),
            groups=Counter(ex.group for ex in items),
            tokens=tokens,
            sha256=digest(path),
        )
        atomic_json(path.with_suffix(".json"), report)
        print(task, role, len(items), tokens, flush=True)
