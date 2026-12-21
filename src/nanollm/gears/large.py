"""One complete 32-pitch cycle for the two installations selected by the exploratory sweep."""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import digest

from . import beam, parts, retrofit, tandem, tournament
from .mount_report import verify_trial


@dataclass(frozen=True)
class Mount(tandem.Mount):
    """The large follower has 32 independent tooth positions and a single track."""

    def __post_init__(self):
        if (
            type(self.clock) is not int
            or not 0 <= self.clock < 32
            or self.second is not None
            or self.stagger
            or self.trim
        ):
            raise ValueError("Invalid 32-tooth mount")
        tandem.Mount(self.span, self.axial, self.clock % 16)


def settings(plan):
    if (
        plan["version"] != "large-cycle-v1"
        or plan["pair"] != "S16-S32"
        or plan["pitches"] != 32
        or len(plan["fine_slots"]) != len(set(plan["fine_slots"]))
        or not set(plan["fine_slots"]) <= set(range(plan["within_load"]))
        or not plan["dt"] > 0
        or len(set(plan["times"])) != len(plan["times"])
    ):
        raise ValueError("Changed large-rotor experiment")
    rng = np.random.default_rng(plan["seed"])
    delta = plan["spread"]
    cases = []
    for load in plan["loads"]:
        # Match angles between all eight designs. The 16 odd starts across
        # the 32-tooth cycle are sampled without replacement within load.
        starts = rng.choice(16, size=plan["within_load"], replace=False) * 2 + 1
        for slot, start in enumerate(starts):
            ds, dz, dw = rng.uniform(-1, 1, size=3)
            cases.append(
                dict(
                    slot=slot,
                    start=int(start),
                    load_pn_nm=load,
                    span_delta=round(float(delta["span"] * ds), 6),
                    axial_delta=round(float(delta["axial"] * dz), 6),
                    scale=round(float(1 + delta["scale"] * dw), 6),
                )
            )
    return cases


def arms(plan):
    return {
        name + "_" + k: edits + mount
        for name, mount in plan["mounts"].items()
        for k, edits in plan["cuts"].items()
    }


def tasks(plan):
    positions = settings(plan)
    for fine in (False, True):
        for i, setup in enumerate(positions):
            if fine and setup["slot"] not in plan["fine_slots"]:
                continue
            for t, arm in itertools.product(plan["times"], arms(plan)):
                yield dict(setup=i, arm=arm, fine=fine, case=dict(setup, pitch_ps=t))


def build(plan, move, start):
    if type(start) is not int or not 0 <= start < 32:
        raise ValueError("Invalid starting index")
    gears = retrofit.mesh(plan["pair"], tuple(move[:2]))
    if start % 16:
        rot = gear_driver(gears.driver, start)
        gears = parts.Mesh(rot, gears.follower)
    return gears, Mount(move[2], move[3], (move[4] - start) % 32)


def gear_driver(rotor, start):
    return beam.reorient(rotor, (start % 16) * rotor.period)


def recipe(plan):
    return dict(
        experiment=tournament.version(plan),
        reference=digest(parts.REFERENCE),
        source={
            p.name: digest(p)
            for p in (
                Path(__file__),
                Path(retrofit.__file__),
                Path(__file__).with_name("mount_report.py"),
            )
        },
        cases=settings(plan),
        designs=arms(plan),
    )


def read(path):
    return json.loads(path.read_bytes())


def validate(row, key, task, plan, move, mesh):
    measure = row["metrics"]
    if (
        row["recipe"] != key
        or row["task"] != task
        or row["move"] != move
        or row["digest"] != tournament.fingerprint(measure)
        or measure.get("mesh", mesh) != mesh
    ):
        raise ValueError("Trial does not match the recipe")
    verify_trial(
        measure,
        move,
        task["case"],
        dict(pitches=plan["pitches"], dt=plan["dt"] / (1 + task["fine"])),
        plan["duty"],
        follower_teeth=32,
    )
    return row


def collect(root, plan, jobs, *, verify):
    if type(jobs) is not int or not 1 <= jobs <= 12:
        raise ValueError("Use one to twelve workers")
    path = root / "recipe.json"
    if verify and not path.is_file():
        raise ValueError("Missing experiment")
    tournament.save(path, recipe(plan))
    key = digest(path)
    lookup = arms(plan)
    brief = SimpleNamespace(**plan["duty"])
    # Construct the graph-checked parts once, before starting any worker.
    for move in lookup.values():
        build(plan, move, 0)
    work = list(tasks(plan))

    def trial(item):
        i, task = item
        move = lookup[task["arm"]]
        case = task["case"]
        gears, mount = build(plan, move, case["start"])
        file = root / "trials" / f"{i:04d}.json"
        if not file.exists() and not verify:
            metrics = tandem.evaluate(
                gears,
                mount,
                brief,
                case,
                pitches=plan["pitches"],
                dt=plan["dt"] / (1 + task["fine"]),
            )
            tournament.save(
                file,
                dict(
                    recipe=key,
                    task=task,
                    move=move,
                    metrics=metrics,
                    digest=tournament.fingerprint(metrics),
                ),
            )
        return validate(read(file), key, task, plan, move, gears.key)

    rows = []
    with ThreadPoolExecutor(jobs) as pool:
        for row in pool.map(trial, enumerate(work)):
            rows.append(row)
            if len(rows) % 40 == 0:
                print("Trials", len(rows), "/", len(work), flush=True)
    if len(list((root / "trials").glob("*.json"))) != len(work):
        raise ValueError("Unexpected trial count")
    return key, rows
