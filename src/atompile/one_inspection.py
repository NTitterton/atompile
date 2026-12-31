"""The prospective one-inspection game and its fixed information boundary."""

from __future__ import annotations

import json
import random
from pathlib import Path

from . import inspection_history as h
from . import inspection_rules as r
from .fetch import digest

PIN = "294eadeeea0704403b5ba0d4a429c58d066b9b65b4af1bb65499db9b77de83a3"
SPEC = Path("configs/one-inspection.json")
PLAN = Path("reports/inspection-drawings.json")
INIT = Path("reports/inspection-initial.json")
ALTS = Path("reports/inspection-alternatives.json")
DEV = Path("reports/inspection-training.json")
TOKENS = Path("reports/inspection-tokens.json")
FIT = Path("reports/inspection-fit.json")
PICKS = Path("reports/inspection-choices.json")
REPORT = Path("reports/one-inspection.json")
EVAL = 2048
GROUP = 16
WIDTH = 512
TRAIN = r.NTRAIN
SEED = 261231193
SEEDS = (2731503, 2731504, 2731505)
CASES = ("observed", "shifted")
PHASES = ("supervised", "fixed", "league")
TESTERS = ("binary", "margin", "binary-ridge", "ridge", "base", "supervised", "fixed", "league")
DESIGNERS = ("neighbors", "binary", "margin", "base", "supervised", "fixed", "league")
PRIMARY = ("league", "ridge")
DETAIL = ("margin", "ridge", "league")
BOOTSTRAP = dict(
    draws=10000, seed=261231194, block=250, interval=[2.5, 97.5], method="inverted_cdf"
)
FLOOR = 1.0e-6
game = h.p.g
screen = h.p.s
old = h.old


def validate(doc):
    spec = dict(
        version="one-inspection-1",
        training=[game.TRAIN, old.DRAWS],
        folds=h.p.model.FOLDS,
        drawings=EVAL,
        seed=SEED,
        group=GROUP,
        changes=r.MOVES,
        openings=16,
        conditions=8,
        primary=list(PRIMARY),
        sampler=BOOTSTRAP,
        tester=list(TESTERS),
        designer=list(DESIGNERS),
        variants=list(CASES),
        rules=dict(
            smoothing=h.p.ADD,
            pooled=r.SHRINK,
            ratio_offset=r.SMALL,
            ridge=r.RIDGE,
            clip=4,
            hazard_floor=FLOOR,
            protection_floor=h.p.FLOOR,
            geometry=h.p.MULT,
            precision=r.SCALE,
            geometry_penalty=h.p.model.PENALTY,
        ),
        recheck=dict(
            field_drafts=32,
            direct_drafts=2,
            steps_fs=[5, 1.25],
            grid=[1, 1],
            selectors=list(DETAIL),
        ),
    )
    opt = doc["optimizer"]
    if (
        any(doc[k] != v for k, v in spec.items())
        or sum(spec["training"]) != TRAIN
        or old.DRAWS != EVAL
        or GROUP != old.SIZE
        or opt["batch"] != GROUP
        or opt["seeds"] != list(SEEDS)
        or (opt["supervised_epochs"], opt["game_epochs"]) != (4, 6)
        or doc["adapter"]
        != dict(layer=35, rank=16, alpha=32, dropout=0, targets=["q", "k", "v", "o"])
    ):
        raise ValueError("Changed one-inspection experiment")


def settings():
    if SPEC.is_symlink() or digest(SPEC) != PIN:
        raise ValueError("Different one-inspection protocol")
    doc = json.loads(SPEC.read_bytes())
    validate(doc)
    for name, pin in doc["sources"].items():
        path = Path(name)
        if path.is_symlink() or digest(path) != pin:
            raise ValueError("Changed source " + name)
    fit = json.loads(Path("configs/shims.json").read_bytes())
    if doc["adapter"] != fit["adapter"] or doc["optimizer"] != fit["fit"]:
        raise ValueError("Changed optimizer or model")
    return doc


def order(seed, epoch, stage):
    if (
        seed not in SEEDS
        or stage not in ("teach", "game")
        or type(epoch) is not int
        or not 0 <= epoch < (4 if stage == "teach" else 6)
    ):
        raise ValueError("Unexpected epoch or seed")
    indices = list(range(TRAIN))
    random.Random(f"inspection-{seed}-{stage}-{epoch}").shuffle(indices)
    return [indices[j : j + GROUP] for j in range(0, TRAIN, GROUP)]


def group(i, training):
    size = TRAIN if training else EVAL
    if type(training) is not bool or type(i) is not int or not 0 <= i < size // WIDTH:
        raise ValueError("Unexpected prompt group")
    return slice(i * WIDTH, (i + 1) * WIDTH)
