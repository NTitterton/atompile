"""Shared contract for choosing two cuts and challenging a design at one opening."""

from __future__ import annotations

import json
import random
from pathlib import Path

from . import brake_design as d
from .fetch import digest

PIN = "6ecd36b4a764da495a3e9661b96f4df727051590e43d3d14d4b6e9eb058886c1"
CFG = Path("configs/brake-players.json")
TASKS = Path("reports/brake-tasks.json")
TOKENS = Path("reports/brake-tokens.json")
FIT = Path("reports/brake-fit.json")
PRED = Path("reports/brake-players.json")
RAW = d.archive(PRED)
RESULTS = Path("reports/brake-results.json")
VERSION = "brake-players-1"
MODEL = "openai/gpt-oss-120b"
REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
TRAIN, TEST, REPEAT = map(d.SIZES.__getitem__, d.PANELS)
STAGES = ("supervised", "fixed", "league")
SEEDS = (27010171, 27010172, 27010173)
ROLES = ("designer", "inspector")
PARTS = {"train": (384,) * 5, "test": (240, 240), "repeat": (120,)}
GROUP = 16
COLS = 16
DIVISOR = 8 * d.SCALE
WIDTH = 384
USED = 376
STRIDE = 11
BASE = 200
MICRO = 4
RANK = 16
ALPHA = 32
WORDS = "ABCDEF01234567"
SCALE = 10**12
VOCAB = tuple(WORDS)
BATCHES = (6, 4)
LIMIT = 36_000_000
SEED_RESAMPLE = 27010174
DRAWS = 20_000


def settings():
    if CFG.is_symlink() or not CFG.is_file() or digest(CFG) != PIN:
        raise ValueError("Changed five-brake players")
    cfg = json.loads(CFG.read_bytes())
    for name, pin in cfg["sources"].items():
        path = Path(name)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed game input " + name)
    old = json.loads(Path("configs/shims.json").read_bytes())
    model = json.loads(Path("configs/models.json").read_bytes())["gpt-oss"]
    opt = old["fit"] | dict(
        seeds=list(SEEDS),
        supervised_epochs=BATCHES[0],
        game_epochs=BATCHES[1],
        designer_kl=0.004,
        tester_kl=0.008,
    )
    enc = cfg["encoding"]
    if (
        cfg["version"] != VERSION
        or cfg["protocol"] != d.PIN
        or cfg["model"] != MODEL
        or model["model"] != MODEL
        or cfg["revision"] != REVISION
        or model["revision"] != REVISION
        or cfg["optimizer"] != opt
        or opt["batch"] != GROUP
        or cfg["adapter"] != old["adapter"]
        or cfg["adapter"]["rank"] != RANK
        or cfg["adapter"]["alpha"] != ALPHA
        or tuple(cfg["stages"]) != STAGES
        or tuple(cfg["roles"]) != ROLES
        or cfg["tasks"] != dict(d.SIZES, choices=COLS, openings=COLS, score_denominator=DIVISOR)
        or {k: tuple(v) for k, v in enc["parts"].items()} != PARTS
        or any(sum(PARTS[k]) != d.SIZES[k] for k in d.PANELS)
        or tuple(enc["codes"]) != d.ACTIONS
        or enc["words"] != WORDS
        or enc["width"] != WIDTH
        or enc["used"] != USED
        or enc["stride"] != STRIDE
        or enc["prefix"] != BASE
        or BASE + COLS * STRIDE != USED
        or USED > WIDTH
        or enc["micro"] != MICRO
        or enc["final_batch"] != GROUP
        or enc["last_repeat"] != REPEAT % GROUP
        or cfg["metrics"]["draws"] != DRAWS
        or cfg["metrics"]["seed"] != SEED_RESAMPLE
        or cfg["metrics"]["percentiles"] != [2.5, 97.5]
        or cfg["controls"]["ridge"] != 16
    ):
        raise ValueError("Inconsistent game configuration")
    return cfg


def hyperparameters(cfg):
    return cfg["optimizer"] | {k: v for k, v in cfg["game"].items() if type(v) in (int, float)}


def sections(split):
    if split not in PARTS:
        raise ValueError("Unknown panel")
    out = []
    start = 0
    for n in PARTS[split]:
        out.append(slice(start, start + n))
        start += n
    return tuple(out)


def order(seed, epoch, stage):
    if (
        type(seed) is not int
        or seed not in SEEDS
        or stage not in ("teach", "game")
        or type(epoch) is not int
        or not 0 <= epoch < BATCHES[int(stage == "game")]
    ):
        raise ValueError("Wrong seed, stage or epoch")
    ids = list(range(TRAIN))
    random.Random(f"five-brakes-{seed}-{stage}-{epoch}").shuffle(ids)
    return [ids[j : j + GROUP] for j in range(0, TRAIN, GROUP)]


def design(pin):
    doc = d.read(d.PLAN, pin)
    if doc["protocol"] != d.PIN or doc["eligibility"] != digest(Path(d.__file__)):
        raise ValueError("Different drawing rules")
    for split in d.PANELS:
        rows = d.names(doc["drafts"][split], split)
        if d.stamp(rows) != doc["inventory"][split]["sha256"]:
            raise ValueError("Changed completion order")
    return doc["drafts"]


def names(reverse=False):
    seq = ["base", *[f"{r}-{phase}-{seed}" for seed in SEEDS for phase in STAGES for r in ROLES]]
    return tuple(reversed(seq) if reverse else seq)


def question(draft, encoding):
    x, y = d.holes(draft)
    body = encoding["question"].format(rim=" ".join(draft), x=x, y=y)
    open_codes = draft.replace("X", "4").replace("Y", "5")

    def triple(w, j):
        return w[(j - 1) % 16] + w[j] + w[(j + 1) % 16]

    markers = []
    for j, code in enumerate(d.ACTIONS):
        filled = d.complete(draft, code)
        markers.append(
            encoding["marker"].format(
                code=code,
                left=triple(filled, x),
                right=triple(filled, y),
                j=j,
                open=triple(open_codes, j),
            )
        )
    return body, markers
