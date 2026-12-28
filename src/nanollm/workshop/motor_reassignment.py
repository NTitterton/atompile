"""Measure only unobserved pairs of a committed answer and an installation."""

from __future__ import annotations

import json
from pathlib import Path

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint
from nanollm.rival import game

from . import motor_live as live
from . import motor_panels as panels

CONFIG = game.ROOT / "configs/motor-reassignment.json"
PIN = "a1ffa5df74bd523f4ac0d05fb13064b82659e9cb9c624a7cf055cc7cd5255a5c"
REPORT = Path("reports/motor-reassignment.json")
NEW_REQUESTS = 82


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed answer reassignment protocol")
    cfg = json.loads(CONFIG.read_bytes())
    if digest(live.SEAL) != cfg["edits"] or cfg["motor"] != panels.g.PIN:
        raise ValueError("Expected the committed motor answers")
    return cfg


def plans(book):
    """For each request retain the assigned motor, baseline and 16 source lanes."""
    cfg = settings()
    if book != live.play.read(live.SEAL):
        raise ValueError("Changed motor edits")
    original = live.plan(book)
    prompts = book["requests"]
    width = len(game.openings())
    choices = []
    for i, b in enumerate(live.initial()):
        machines = [game.Build(*r["builds"]["motor"]) for r in prompts[i % width :: width]]
        cut = game.Build(0, 59, b.span, b.axial, b.clock)
        choices.append(dict(motor=[machines[i // width]], rule=[cut], assigned=machines))
    full = dict(panels.schedule("live", choices, PIN), stage="assignment")
    missing = []
    total = extra = 0
    for i, (case, prior) in enumerate(zip(full["cases"], original["cases"], strict=True)):
        if case["installation"] != prior["installation"] or original["mode"] != full["mode"]:
            raise ValueError("Expected identical measured conditions")
        total += len(case["builds"])
        new = [p for p in case["builds"] if p not in prior["builds"]]
        if new:
            extra += len(new)
            missing.append(
                dict(
                    request=i,
                    installation=case["installation"],
                    builds=new,
                    groups=dict(missing=list(range(len(new)))),
                )
            )
    partial = dict(full, cases=missing, stage="alternative", source=fingerprint(full))
    sizes = dict(
        openings=width,
        each=len(prompts) // width,
        motor_designs=len({tuple(r["builds"]["motor"]) for r in prompts}),
        assignments=total,
        reused=total - extra,
        new=extra,
        new_starts=4 * extra,
    )
    if sizes != cfg["counts"] or len(missing) != NEW_REQUESTS:
        raise ValueError("Unexpected assignment counts")
    return original, partial, full


def match(case, c, values):
    if c["installation"] != case["installation"]:
        raise ValueError("Different installation for reassignment")
    lookup = {tuple(b): v for b, v in zip(c["builds"], values, strict=True)}
    if len(lookup) != len(values) or any(len(r) != 4 for r in values):
        raise ValueError("Duplicate machine or incomplete launch data")
    return lookup


def join(full, prior, measured, supplement, fresh):
    """A physical trial has exactly one origin, even if many lanes refer to it."""
    if prior["mode"] != full["mode"] or supplement["mode"] != full["mode"]:
        raise ValueError("Different measurement settings")
    remaining = {}
    for case, block in zip(supplement["cases"], fresh, strict=True):
        i = case["request"]
        if i in remaining:
            raise ValueError("Repeated supplementary installation")
        remaining[i] = case, block
    for i, (case, old, batch) in enumerate(
        zip(full["cases"], prior["cases"], measured, strict=True)
    ):
        saved = match(case, old, batch)
        if i in remaining:
            new = match(case, *remaining.pop(i))
            if saved.keys() & new.keys() or not new.keys() <= set(map(tuple, case["builds"])):
                raise ValueError("Repeated measurement or extraneous machine")
            saved.update(new)
        if not all(tuple(x) in saved for x in case["builds"]):
            raise ValueError("Missing measurement for assignment")
        yield [saved[tuple(x)] for x in case["builds"]]
    if remaining:
        raise ValueError("Unexpected supplementary installation")


def collect(root, book, *, pool=None, reserve=10, contacts=False):
    original, partial, full = plans(book)
    stamp, measured = panels.collect(root, original)
    more, fresh = panels.collect(root, partial, pool=pool, reserve=reserve, contacts=contacts)
    if more["host"] != stamp["host"] or more["launches"] != settings()["counts"]["new_starts"]:
        raise ValueError("Expected both panels to use the same motor build")
    result = list(join(full, original, measured, partial, fresh))
    info = dict(
        protocol=PIN, edits=digest(live.SEAL), plan=fingerprint(full), live=stamp, additional=more
    )
    return full, result, info
