"""Turn matched Two Drives training trials into choices of cuts or shaft mounting."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from . import guide
from . import repair_set as labels
from .fetch import digest
from .snapshot import Snapshot

ARMS = ("mount", "catalog", "new")
ROUNDS = tuple(f"round{i}" for i in range(4))
CASES = {"screen": 4, **dict.fromkeys(ROUNDS, 8)}
FIELDS = ("s8_mask", "h16_mask", "span", "axial", "clock")
CUTS = (
    "flank-",
    "flank+",
    "tip-",
    "tip+",
    "diagonal-",
    "diagonal+",
    "upper-",
    "upper+",
    "lower-",
    "lower+",
)
RIVALS = "393dc3ed6efa7cfc0f4e2cfbc2d448962d310bb4dd089f8a410c4b1d458defe3"
SCORE = "Half the fraction passing all eight starts plus half the fraction of starts passed, at 20 fs. Excludes work tie breaks."


def compact(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read(db, name):
    for batch in db.batches(name, "train"):
        for row in batch.to_pylist():
            if row["stage"] in CASES:
                yield row
            elif row["stage"] not in ("parents", "confirm"):
                raise ValueError("Unexpected split or stage in training rows")


def condition(row, cfg):
    """Keep the normalized inputs in the audit. Render each operating point in physical units."""
    duty, bounds = cfg["duty"], cfg["tolerance"]
    start = row["start"]
    if (
        type(start) is not int
        or start not in range(bounds["start_teeth"])
        or any(
            type(row[k]) not in (int, float) or not -1 <= row[k] <= 1
            for k in ("span", "axial", "pitch", "load", "diameter")
        )
    ):
        raise ValueError("Invalid training installation")
    return [
        start,
        bounds["span_angstrom"] * row["span"],
        bounds["axial_angstrom"] * row["axial"],
        duty["pitch"] + bounds["pitch_ps"] * row["pitch"],
        duty["load"] + bounds["load_pn_nm"] * row["load"],
        1.0 + bounds["diameter"] * row["diameter"],
    ]


def ordered(choices):
    """Stable action order shared by text prompts and the two-player environment."""
    return sorted(choices, key=lambda s: hashlib.sha256(s.encode()).digest())


def prompt(hold, choices, settings):
    """No outcome, search arm, candidate index, or rank is available to the model."""
    options = ordered(choices)
    return "\n".join(
        (
            "Choose one rigid S8–H16 gear pair for every listed installation. Return just one offered JSON object.",
            "span and axial are shaft separation and offset in Å. clock is the follower register in teeth.",
            "Each mask removes carbon rows on every tooth and caps exposed bonds. Bits 0 through 9 are "
            + compact(CUTS)
            + ".",
            "Each installation tests both signs, at speed and from rest, with prescribed speed and steady torque.",
            "Complete 16 nominal pitches without losing engagement. Keep the peak reaction at most 8 nN and the closest approach at least 0.68 contact diameters. Under torque, also track speed.",
            "Maximize the mean of the fraction of installations passing all eight starts and the fraction of starts passing.",
            "Installation fields are starting tooth, span and axial errors (Å), period (ps per pitch), brake load magnitude (pN nm) and diameter multiplier.",
            compact(settings),
            "Current machine",
            hold,
            "Options",
            *options,
        )
    )


def measured(db, cfg):
    """Recover exact scores in integer units of 1 / (16 * installation count)."""
    machines, draws, values = {}, defaultdict(dict), defaultdict(dict)
    for row in read(db, "panels"):
        stage, cid, uid = row["stage"], row["candidate"], row["id"]
        key = stage, cid
        build = row["build"]
        if (
            set(build) != set(FIELDS)
            or any(type(build[k]) is not int or build[k] not in range(1024) for k in FIELDS[:2])
            or type(build["clock"]) is not int
            or build["clock"] not in range(cfg["design"]["clock"])
            or any(
                type(build[k]) not in (int, float)
                or not cfg["design"][k][0] <= build[k] <= cfg["design"][k][1]
                for k in ("span", "axial")
            )
        ):
            raise ValueError("Invalid design in training panels")
        design = tuple(build[k] for k in FIELDS)
        if (
            type(cid) is not int
            or cid < 0
            or uid in values[key]
            or machines.setdefault(key, design) != design
            or draws[stage].setdefault(uid, row["installation"]) != row["installation"]
        ):
            raise ValueError("Duplicate or unmatched training measurement")
        speed, torque = row["speed_passed"], row["torque_passed"]
        if any(type(n) is not int or n not in range(5) for n in (speed, torque)):
            raise ValueError("Invalid start counts")
        total = speed + torque
        grade = total + 8 * (total == 8)
        if row["passed"] != total or row["score"] != grade / 16:
            raise ValueError("Failed to reproduce training score")
        values[key][uid] = (speed, torque, grade)
    if set(draws) != set(CASES):
        raise ValueError("Missing training stage")
    for stage, n in CASES.items():
        if set(draws[stage]) != {f"{stage}.{i:04}" for i in range(n)}:
            raise ValueError("Missing training installation")
    for key, items in values.items():
        if set(items) != set(draws[key[0]]):
            raise ValueError("Incomplete training panel")
    return machines, draws, values


def menus(members):
    """An incumbent and up to two other cuts, or an incumbent and five shaft adjustments."""
    for i in range(286):
        yield f"screen.{i:03}", [members["screen", a, i] for a in ARMS]
    for stage in ROUNDS:
        for arm in ARMS:
            for lane in range(8):
                yield f"{stage}.{arm}.{lane}", [members[stage, arm, lane * 6 + i] for i in range(6)]


def compare(rows, designs):
    if len({(r["source"], r["lane"]) for r in rows}) != 1:
        raise ValueError("Different source machines in a choice")
    if rows[0]["stage"] == "screen":
        axis = int(rows[0]["slot"] >= 143)
        base = designs[0]
        if (
            any(x[:axis] + x[axis + 1 :] != base[:axis] + base[axis + 1 :] for x in designs)
            or designs[-1] in designs[:-1]
        ):
            raise ValueError("A cut comparison must change only one rotor at a fixed mounting")
    elif any(a[:2] != designs[0][:2] for a in designs):
        raise ValueError("A mounting comparison must retain both rotor shapes")


def examples(db, cfg):
    machines, draws, values = measured(db, cfg)
    settings = {
        stage: [condition(v, cfg) for _, v in sorted(d.items())] for stage, d in draws.items()
    }
    members = {}
    for r in read(db, "members"):
        k = r["stage"], r["arm"], r["slot"]
        if (
            k in members
            or k[1] not in ARMS
            or type(k[2]) is not int
            or k[2] not in range(286 if k[0] == "screen" else 48)
        ):
            raise ValueError("Unexpected or duplicate training slot")
        members[k] = r
    if len(members) != len(ARMS) * (286 + 48 * len(ROUNDS)) or {
        (r["stage"], r["candidate"]) for r in members.values()
    } != set(machines):
        raise ValueError("Incomplete or unmatched training options")
    groups = {}
    for uid, batch in menus(members):
        stage = batch[0]["stage"]
        keys = [(stage, r["candidate"]) for r in batch]
        designs = [machines[k] for k in keys]
        compare(batch, designs)
        choices = {}
        for key, design in zip(keys, designs, strict=True):
            action = compact(dict(zip(FIELDS, design, strict=True)))
            sequence = [v for _, v in sorted(values[key].items())]
            if choices.setdefault(action, sequence) != sequence:
                raise ValueError("Inconsistent scores for the same physical design")
        hold = next(iter(choices))
        scores = {
            action: math.fsum(v[2] for v in seq) / (16 * len(seq))
            for action, seq in choices.items()
        }
        question = prompt(hold, choices, settings[stage])
        if question not in groups:
            groups[question] = dict(
                **labels.ranked(question, [], hold, scores),
                stage=stage,
                installations=dict(sorted(draws[stage].items())),
                starts=choices,
                members=[],
            )
        entry = groups[question]
        if entry["stage"] != stage or entry["starts"] != choices:
            raise ValueError("Repeated training prompt with different results")
        entry["decisions"].append(uid)
        entry["members"].append(batch)
    yield from groups.items()


def training(source, sha256=None):
    """Open a verified Two Drives release and the settings shared by its training games."""
    ref = guide.read()["editions"].get("two-drives")
    if sha256 is None and ref:
        sha256 = ref["manifest"]
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("Use the published Two Drives edition or supply its manifest SHA-256")
    db = Snapshot(source, sha256=sha256)
    source_url = "https://github.com/NTitterton/atompile/blob/main/docs/two-drives.md"
    if ref and ref["manifest"] == sha256:
        source_url = (
            "https://huggingface.co/datasets/nicktitterton/atompile/tree/" + ref["revision"]
        )
    path = labels.provenance(db, "rivals.json")
    if digest(path) != RIVALS:
        raise ValueError("Different installation settings")
    return db, json.loads(path.read_bytes()), source_url


def build(source, dest, *, minimum=0.0, sha256=None):
    db, cfg, source_url = training(source, sha256)
    dest = Path(dest)
    labels.check_destination(dest, minimum, db)
    return labels.publish(
        db,
        dest,
        examples(db, cfg),
        minimum,
        source=source_url,
        version="atompile-drive-choices-v1",
        parent=db.sha256,
        include_layout=False,
        score=SCORE,
        mask_bits=list(CUTS),
        starts="For each design, one triple per installation in ID order. Prescribed-speed passes, steady-torque passes, then the total number of passes plus eight for passing all eight.",
        choices="Screen changes one rotor under a shared mounting. Rounds change only the mounting. The hold is the unchanged cut or the incoming mounting. Each prompt keeps its own installations.",
    )
