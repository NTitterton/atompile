"""Independent option orders for a two-player, five-load gear task."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from . import three_neighbors as history
from .fetch import digest

r = history.current
d, p, task = r.d, r.p, r.tasks
VERSION = "shuffled-cuts-1"
PIN = "e94b8f463399cf517c65348b344670a750a15851b6d625667eb1ee56dfb57b78"
CFG = Path("configs/shuffled-cuts.json")
PLAN = Path("reports/shuffled-cuts.json")
TOKENS = Path("reports/shuffled-inputs.json")
FIT = Path("reports/shuffled-fit.json")
PRED = Path("reports/shuffled-choices.json")
RAW = d.archive(PRED)
GEARS = Path("reports/shuffled-gears.json")
HISTORY = d.archive(GEARS)
RESULT = Path("reports/shuffled-scores.json")
VIEWS = ("standard", "shuffled", "mirrored")
ARMS = ("original", "mixed")
ROWS = {"train": p.TRAIN, "test": p.TEST}
IDENTITY = tuple(range(16))
SEEDS = {"train": 270102502, "test": 270102503}
M = p.TEST
SCALE = 128 * d.SCALE


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed shuffle protocol")
    cfg = json.loads(CFG.read_text())
    if (
        cfg["version"] != VERSION
        or cfg["revision"] != p.REVISION
        or tuple(cfg["presentations"]) != VIEWS
        or tuple(cfg["seeds"]) != p.SEEDS
        or cfg["drawing_seed"] != 270102501
        or cfg["primary"]["questions"] != M
        or cfg["primary"]["divisor"] != SCALE * M
        or cfg["primary"]["seed"] != 270102504
        or any(
            tuple(cfg["groups"][k]) != p.PARTS[k] or cfg[k + "_seed"] != seed
            for k, seed in SEEDS.items()
        )
        or any(Path(k).is_symlink() or digest(Path(k)) != v for k, v in cfg["sources"].items())
    ):
        raise ValueError("Different games, seed or checkpoint")
    p.settings()
    return cfg


def draw(past, blocked):
    cfg = settings()
    rng = random.Random(cfg["drawing_seed"])
    accepted = set()
    counts = Counter(regular=0, balance=0, history=0, related=0)
    questions = [
        d.propose(rng, pair, past, blocked, accepted, counts) for pair in d.PAIRS for _ in range(4)
    ]
    wheels = r.words(questions, M)
    if (
        accepted != set(map(r.e.cycle, wheels))
        or not past.isdisjoint(accepted)
        or len(accepted) != M * 16
        or any(d.s.number(w) in blocked for w in wheels)
    ):
        raise ValueError("Overlap with previous drawings or forbidden balance")
    return dict(
        version=VERSION,
        protocol=PIN,
        source=digest(Path(__file__)),
        previous=cfg["sources"][str(history.PLAN)],
        history=len(past),
        excluded=d.stamp(sorted(past)),
        unbalanced=len(blocked),
        balance=d.stamp(sorted(blocked)),
        rejected=dict(counts),
        rotations=len(accepted),
        drawings=questions,
        words=d.stamp(wheels),
        maps={split: d.stamp(orders(split, "shuffled")) for split in ROWS},
    )


def fresh(pin):
    cfg = settings()
    doc = d.read(PLAN, pin)
    rows = doc["drawings"]
    if (
        doc["version"] != VERSION
        or doc["protocol"] != PIN
        or doc["source"] != digest(Path(__file__))
        or doc["previous"] != cfg["sources"][str(history.PLAN)]
        or doc["rotations"] != M * 16
        or doc["maps"] != {k: d.stamp(orders(k, "shuffled")) for k in ROWS}
        or doc["words"] != d.stamp(r.words(rows, M))
        or [d.holes(q) for q in rows] != [pair for pair in d.PAIRS for _ in range(4)]
    ):
        raise ValueError("Unexpected shuffled test set")
    return rows


def orders(split, view):
    """Return marker to physical option, once for each role in each drawing."""
    if split not in ROWS or view not in VIEWS or split == "train" and view != "shuffled":
        raise ValueError("Unregistered presentation")
    rng = random.Random(SEEDS[split])

    def shuffle():
        z = list(IDENTITY)
        rng.shuffle(z)
        return tuple(z)

    if view == "standard":
        return ((IDENTITY, IDENTITY),) * ROWS[split]
    rows = tuple((shuffle(), shuffle()) for _ in range(ROWS[split]))
    if view == "mirrored":
        return tuple((cuts[::-1], openings) for cuts, openings in rows)
    return rows


def validate(pair):
    if (
        type(pair) is not tuple
        or len(pair) != 2
        or any(
            type(x) is not tuple
            or len(x) != 16
            or any(type(i) is not int for i in x)
            or sorted(x) != list(IDENTITY)
            for x in pair
        )
    ):
        raise ValueError("Expected two independent permutations of 0 through 15")
    return pair


def render(draft, encoding, pair):
    cuts, openings = validate(pair)
    base, markers = p.question(draft, encoding)
    if len(markers) != 16 or any(t.count("@") != 1 for t in markers):
        raise ValueError("Expected a cut and opening in each marker")
    halves = [k.split("@") for k in markers]
    return base, [halves[i][0] + "@" + halves[j][1] for i, j in zip(cuts, openings, strict=True)]


def indices(split, view):
    rows = orders(split, view)
    return np.array([validate(k) for k in rows], dtype=np.int64)


def table(bank):
    """Index training rewards in display order. Check by scattering back to physical order."""
    task.pack(bank)
    rot = indices("train", "shuffled")
    ix = np.arange(p.TRAIN)[:, None, None], rot[:, 0, :, None], rot[:, 1, None, :]
    selected = bank[ix]
    proof = np.full_like(bank, -1)
    proof[ix] = selected
    if not np.array_equal(proof, bank):
        raise ValueError("Inconsistent training payoffs")
    return selected
