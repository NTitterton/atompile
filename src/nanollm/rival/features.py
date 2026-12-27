"""Geometry, motion diagnostics and the independent joint-design teaching set."""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache

import numpy as np

from atompile.fetch import digest
from nanollm.gears import carve, joint

from . import game


@lru_cache(maxsize=1)
def codes():
    return tuple(tuple(sorted(menu)) for menu in joint.parts_bank())


def discrete_axes():
    d = game.settings()["design"]
    return (*codes(), tuple(d["span_steps"]), tuple(d["axial_steps"]), tuple(range(16)))


@lru_cache(maxsize=2)
def geometry(side):
    """Invariants in rotor coordinates, relative to the original part on that side."""
    menu = joint.parts_bank()[side]
    ref = menu[0].part
    zlimit = np.max(np.abs(ref.atoms.xyz[:, 2]))
    radius = ref.radius

    def basis(part):
        xyz = part.atoms.xyz
        rim = np.clip((np.hypot(*xyz[:, :2].T) - radius + 6) / 6, 0, 1)
        band = np.digitize(xyz[:, 2], [-zlimit / 3, zlimit / 3])
        return [
            rim[(part.atoms.numbers == z) & (band == j)].sum() / part.teeth
            for z in (1, 6)
            for j in range(3)
        ]

    old = np.array(basis(ref))
    fields = []
    for code in codes()[side]:
        edit = menu[code]
        part = edit.part
        stats = [float(t in edit.recipe) for t in carve.TYPES]
        stats.extend(
            [
                (part.radius - radius) / 2,
                10 * (part.inertia / ref.inertia - 1),
                (len(part.atoms) - len(ref.atoms)) / (40 * ref.teeth),
            ]
        )
        stats.extend(((np.array(basis(part)) - old) / 8).tolist())
        fields.append(stats)
    array = np.array(fields)
    if array.shape != (44, 19) or not np.isfinite(array).all() or np.any(array[0]):
        raise ValueError("Unexpected atomic features")
    array.flags.writeable = False
    return array


def design(move):
    a, b, x, y, k = move
    phase = k * 2 * math.pi / 16
    return [
        *geometry(0)[codes()[0].index(a)],
        *geometry(1)[codes()[1].index(b)],
        (x - 81) / 2,
        y / 6,
        math.cos(phase),
        math.sin(phase),
    ]


def disturbance(stress):
    phase = stress.start * 2 * math.pi / 8
    return [math.cos(phase), math.sin(phase), *stress.vector[1:]]


def observation(row, case):
    """Never show another design, hidden grades or a winner to the actor."""
    sign = math.copysign(1, case["load_pn_nm"])
    load = (abs(case["load_pn_nm"]) - 925) / 275
    speed = (case.get("pitch_ps", row.get("pitch_ps", 42)) - 42) / 10
    signal = [
        sign,
        float(case.get("cold", False)),
        case.get("span_delta", 0) / 0.23,
        case.get("axial_delta", 0) / 0.92,
        load,
        speed,
        (case.get("scale", 1) - 1) * 100,
        math.cos(case["start"] * math.pi / 4),
        math.sin(case["start"] * math.pi / 4),
        float(row["status"] == "completed"),
        float(row["admissible"]),
        float(row["status"] == "unseated"),
        float(row["status"] == "slipped"),
        float(row["status"] == "collision"),
        row["credit"],
        row["utility"],
        row.get("delivery_fraction") or 0.0,
        (row.get("peak_reaction_nn", 8) - 8) / 4,
        (row.get("min_r_over_sigma", 0.68) - 0.68) / 0.1,
        row.get("peak_phase_teeth", 0.3) / 0.3 - 1,
        (row.get("ratio_fraction", 1) - 1) / 0.05,
        row.get("initial_phase_teeth", 0.0) / 0.25,
    ]
    return [max(-3.0, min(3.0, v)) for v in signal]


def readings(records, cases):
    return [observation(row, case) for row, case in zip(records, cases, strict=True)]


def encoding(parent, target):
    table = discrete_axes()
    return [
        table[0].index(target[0]),
        table[1].index(target[1]),
        *(int(np.argmin(np.abs(np.array(table[i]) - (target[i] - parent[i])))) for i in (2, 3)),
        (target[-1] - parent[-1]) % 16,
    ]


def action(parent, tokens, noise):
    table = discrete_axes()
    move = parent.program
    if (
        len(tokens) != 5
        or any(
            type(v) is not int or v not in range(len(k)) for v, k in zip(tokens, table, strict=True)
        )
        or len(noise) != 2
        or not all(math.isfinite(x) for x in noise)
    ):
        raise ValueError("Malformed machine edit")
    des = game.settings()["design"]
    x, y = (
        round(
            float(
                np.clip(
                    move[i] + table[i][tokens[i]] + noise[i - 2] * des["jitter"][i - 2], *des[field]
                )
            ),
            6,
        )
        for i, field in ((2, "span"), (3, "axial"))
    )
    return game.Build(table[0][tokens[0]], table[1][tokens[1]], x, y, (move[4] + tokens[4]) % 16)


def training():
    cfg = game.settings()["warm_start"]
    source = game.ROOT / "reports/joint-train.json.gz"
    menu = game.ROOT / "reports/joint-menu.json"
    if digest(source) != cfg["training_sha256"] or digest(menu) != cfg["menu_sha256"]:
        raise ValueError("Changed supervised training data")
    rows = json.loads(gzip.decompress(source.read_bytes()))["rows"]
    cuts = [r["cuts"] for r in json.loads(menu.read_bytes())["programs"]]
    if len(rows) != 2400 or len(cuts) != 15 or len({r["id"] for r in rows}) != 160:
        raise ValueError("Wrong split or size")

    def location(r):
        z = r["results"]["nominal"]
        c = r["conditions"]["nominal"]
        return [
            *cuts[r["program"]],
            round(z["span_angstrom"] - c["span_delta"], 5),
            round(z["axial_angstrom"] - c["axial_delta"], 5),
            z["clock"],
        ]

    features, motions, labels, parts = [], [], [], []
    for i in range(0, len(rows), 15):
        group = rows[i : i + 15]
        if len({r["id"] for r in group}) != 1 or [r["program"] for r in group] != list(range(15)):
            raise ValueError("Misaligned teaching programs")
        best = max(group, key=lambda r: game.grade(list(r["results"].values()), training=True))
        for r in group:
            move = location(r)
            features.append(design(move))
            motions.append(readings(r["results"].values(), r["conditions"].values()))
            labels.append(encoding(move, location(best)))
            parts.append(encoding(move, move)[:2])
    return tuple(np.asarray(x) for x in (features, motions, parts, labels))
