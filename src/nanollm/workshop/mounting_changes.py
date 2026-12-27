"""Resolve the effect of exchanging three mounting settings on two locked machines."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from atompile.fetch import digest
from nanollm.rival import evaluation as ev
from nanollm.rival import game, league

from . import permanent

CONFIG = Path("configs/mounting-changes.json")
PIN = "a351b93f071768eb9b28adc849de67a365df448f9e6d6646c425e8b11db3cb51"
ROOT = Path("runs/mounting-changes")
LABELS = tuple(map("".join, product("01", repeat=3)))
FIELDS = ("span", "axial", "clock")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different mounting study")
    cfg = json.loads(CONFIG.read_bytes())
    if (
        tuple(cfg["fields"]) != FIELDS
        or cfg["panel"] != "test"
        or cfg["installations"] != game.settings()["test"]["installations"]
        or cfg["additional_launches"] != cfg["installations"] * (len(LABELS) - 2) * 4
    ):
        raise ValueError("Different budget or coordinates")
    return cfg


def exchange(original, trained):
    """Use the intact driver and cut 059 on every point of this factorial design."""
    choices = (original, trained)
    if any(b.program[:2] != [0, 59] for b in choices):
        raise ValueError("Hold both cuts fixed")
    result = {
        label: game.Build(
            0,
            59,
            *(getattr(choices[int(bit)], key) for bit, key in zip(label, FIELDS, strict=True)),
        )
        for label in LABELS
    }
    if len(set(result.values())) != 8:
        raise ValueError("All three settings must change")
    return result


def specifications():
    cfg = settings()
    book = permanent.locked(permanent.SEAL, cfg["selection"])
    if any(book["deployments"][k] != cfg[k] for k in ("original", "trained")):
        raise ValueError("The two unadjusted winners have changed")
    all_choices = exchange(*(game.Build(*cfg[k]) for k in ("original", "trained")))
    original = permanent.panel("test", book)
    options = {k: [all_choices[k]] for k in LABELS[1:-1]}
    experiment = permanent.experiment(
        "test",
        options,
        [],
        dict(protocol=PIN, selection=cfg["selection"], source=digest(Path(__file__))),
    )
    if (
        original[2] != experiment[2]
        or set(original[1]) & set(experiment[1])
        or len(set(original[1]) & set(all_choices.values())) != 2
    ):
        raise ValueError("Overlapping mixtures or a different installation schedule")
    return all_choices, original, experiment


def check_host(folder, expected, *, allow_missing=False):
    """Require identical simulator and host receipts within every comparison."""
    for i in range(settings()["installations"]):
        path = ev.record_path(folder, i)
        if allow_missing and not path.exists():
            continue
        if league.restore(path)["run"] != expected:
            raise ValueError("Compute every mounting on the same numerical build")
