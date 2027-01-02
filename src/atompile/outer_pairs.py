"""Matched views of the same completed tooth neighborhoods and a numerical stopping rule."""

from __future__ import annotations

import json
from pathlib import Path

from . import fine_cuts as fine
from . import reward_steps as reward
from .fetch import digest

d, p = reward.d, reward.p
CFG = Path("configs/outer-pairs.json")
PIN = "98360768c750da07a9e18b3a2931750f563b5bc73bb3b2f64ce2a66b1cc255c4"
VERSION = "outer-pairs-1"
VIEWS = ("masked", "visible")
SPLITS = ("train", "test")
TOKENS = Path("reports/outer-inputs.json")
FIT = Path("reports/outer-training.json")
BASE = 168
STRIDE = 13
POLICIES = tuple(f"{view}_{stage}" for view in VIEWS for stage in p.STAGES)
REFERENCES = ("league", "local", "zero")
PRIMARY = ("visible_league", "masked_league")
RESAMPLE = 270102401


def settings():
    if CFG.is_symlink() or digest(CFG) != PIN:
        raise ValueError("Changed outer-pair protocol")
    cfg = json.loads(CFG.read_bytes())
    for key, pin in cfg["sources"].items():
        path = Path(key)
        if path.is_symlink() or not path.is_file() or digest(path) != pin:
            raise ValueError("Changed source " + key)
    enc, train, test = cfg["encoding"], cfg["fit"], cfg["test"]
    if (
        cfg["version"] != VERSION
        or tuple(cfg["contexts"]) != VIEWS
        or (enc["prefix"], enc["option"], enc["used"], enc["width"])
        != (BASE, STRIDE, p.USED, p.WIDTH)
        or enc["outer"] != [-2, 2]
        or enc["missing"] != "99"
        or BASE + 16 * STRIDE != p.USED
        or train["checkpoint"] != p.REVISION
        or tuple(train["seeds"]) != p.SEEDS
        or tuple(train["roles"]) != p.ROLES
        or tuple(train["stages"]) != p.STAGES
        or train["epochs"] != [6, 4, 4]
        or train["turns"] != sum(train["epochs"]) * len(p.SEEDS) * p.TRAIN // p.GROUP
        or train["batch"] != p.GROUP
        or train["groups"] != len(p.PARTS["train"])
        or test["groups"] != len(p.PARTS["test"])
        or tuple(test["seeds"]) != p.SEEDS
        or tuple(test["policies"]) != POLICIES
        or tuple(test["references"]) != REFERENCES
        or tuple(test["primary"]) != PRIMARY
        or test["resample"] != RESAMPLE
        or test["draws"] != p.DRAWS
        or test["ranks"] != [500, 19501]
        or p.TEST != reward.M
        or cfg["sources"][str(fine.CONFIG)] != fine.PIN
        or cfg["sources"][str(reward.CFG)] != reward.PIN
    ):
        raise ValueError("Incompatible comparison")
    return cfg


def acceptable(original, joint):
    """The second numerator counts two grids and the original counts one."""
    if type(original) is not int or type(joint) is not int:
        raise ValueError("Expected integer work differences")
    return original > 0 and joint > 0 and abs(joint - 2 * original) < 2 * original


def gate(pin):
    source = settings()["sources"]
    record = d.read(fine.RESULT, pin)
    known = d.read(p.RESULTS, source[str(p.RESULTS)])["panels"]["test"]["actors"]
    baseline = known["league"]["credit"] - known["supervised"]["credit"]
    gaps = record["gaps"]
    if (
        record["version"] != "fine-cuts-1"
        or record["protocol"] != fine.PIN
        or record["choices"] != source[str(fine.CHOICES)]
        or record["study"] != digest(Path(fine.__file__))
        or record["questions"] != p.TEST
        or any(
            len(gaps[k]) != p.TEST
            or any(type(v) is not int or abs(v) > fine.SCALE[k] for v in gaps[k])
            for k in ("20fs", "joint")
        )
        or sum(gaps["20fs"]) != baseline
    ):
        raise ValueError("Different original study")
    both = sum(gaps["joint"])
    if record["primary"] != both / (p.TEST * fine.SCALE["joint"]) or record[
        "original"
    ] != baseline / (p.TEST * fine.CREDIT):
        raise ValueError("Inconsistent fine comparison")
    return dict(
        fine=pin,
        original=2 * baseline,
        joint=both,
        divisor=p.TEST * fine.SCALE["joint"],
        proceed=acceptable(baseline, both),
    )


def panels(pin):
    source = settings()["sources"]
    return {"train": p.design(source[str(d.PLAN)])["train"], "test": reward.fresh(pin)}


def question(draft, encoding, view):
    if view not in VIEWS:
        raise ValueError("Unknown presentation")
    x, y = d.holes(draft)
    body = encoding["question"].format(rim=" ".join(draft), x=x, y=y)
    open_codes = draft.replace("X", "4").replace("Y", "5")

    def triple(w, j):
        return w[(j - 1) % 16] + w[j] + w[(j + 1) % 16]

    def outer(w, j):
        if view == "masked":
            return encoding["missing"]
        return "".join(w[(j + offset) % 16] for offset in encoding["outer"])

    markers = []
    for j, code in enumerate(d.ACTIONS):
        filled = d.complete(draft, code)
        markers.append(
            encoding["marker"].format(
                code=code,
                left=triple(filled, x),
                right=triple(filled, y),
                outer_x=outer(filled, x),
                outer_y=outer(filled, y),
                j=j,
                open=triple(open_codes, j),
            )
        )
    return body, markers
