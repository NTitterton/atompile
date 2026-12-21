"""Reconstruct the capped-motor game from a pinned dataset without reading validation."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import combinations, product

import numpy as np
import pyarrow as pa

from atompile import resources
from atompile.fetch import digest
from atompile.snapshot import Snapshot

from . import command, data, motor, study
from .game import Payoffs, action

PLAN = resources.SOURCES.parent / "configs/bevel-control.json"
PIN = "edfac92683fdc802635cbbd176b5d5f15b90b0e2a87a87a08d2f951ae8a21c77"
SHAPE = (81, 16, 4)
QUARTET = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")
ACTIONS = pa.schema([("index", data.INT), ("design", data.DESIGN), data.MOTORS.field("motor")])
FIELDS = (
    "drive_a",
    "output_a",
    "lateral_a",
    "phase_teeth",
    "start_teeth",
    "pitch_ps",
    "load_pn_nm",
)
CONDITIONS = pa.schema([("case", data.INT), *data.numbers(" ".join(FIELDS))])
LAUNCH = data.MOTORS.append(pa.field("endpoint", data.MOTORS.field("first_turn").type))


def settings():
    if digest(PLAN) != PIN:
        raise ValueError("Expected the capped-motor protocol")
    return json.loads(PLAN.read_bytes())


def actions(base, menu, *, start=0):
    return pa.Table.from_pylist(
        [
            dict(index=i, design=asdict(study.candidate(base, grid, [0] * 7)), motor=asdict(m))
            for i, (grid, m) in enumerate(menu, start=start)
        ],
        schema=ACTIONS,
    )


def conditions(installs):
    return pa.Table.from_pylist(
        [dict(case=k, **dict(zip(FIELDS, row, strict=True))) for k, row in enumerate(installs)],
        schema=CONDITIONS,
    )


def encode(rows, stage):
    values = [dict(r) for r in rows]
    endpoint = pa.array([r.pop("endpoint") for r in values], type=LAUNCH.field("endpoint").type)
    table = data.encode(values, stage, transfer=True).append_column("endpoint", endpoint)
    if not table.schema.equals(LAUNCH) or table["endpoint"].to_pylist() != [
        r["endpoint"] for r in rows
    ]:
        raise ValueError("Changed startup snapshot")
    return table


def decode(table, stage):
    if not table.schema.equals(LAUNCH):
        raise ValueError("Wrong capped motor schema")
    rows = data.decode(table.remove_column(len(data.MOTORS)), stage, transfer=True)
    for r, end in zip(rows, table["endpoint"].to_pylist(), strict=True):
        r["endpoint"] = end
    return rows


def menu_and_cases():
    """Build the two sides' action descriptions using only the training configuration."""
    base = command.settings()
    cfg = settings()
    q = cfg["motor_options"]
    a, b, *tail = study.designs(base)[cfg["design"]["center"]]
    moves = cfg["design"]["delta_angstrom"]
    menu = [
        ((a + x, b + y, *tail), motor.Motor(z, k, q["limit"], q["inertia"], q["interval_ps"]))
        for x, y, z, k in product(moves, moves, q["bias"], q["gain"])
    ]
    installations = study.conditions(dict(base, testing=cfg["train"]), "testing")
    return cfg, base, menu, installations


def training(db):
    """Inspect the public program, installation and launch tables on train only."""
    cfg, base, menu, cases = menu_and_cases()
    for config, reference in [
        ("programs", actions(base, menu)),
        ("installations", conditions(cases)),
    ]:
        view = pa.Table.from_batches(list(db.batches(config, "train")))
        if not reference.equals(view):
            raise ValueError("Different training menu or installations")
    credit = np.full(SHAPE, np.nan)
    passed = np.zeros(SHAPE, bool)
    plan = cfg["train"]
    for batch in db.batches("launches", "train", batch_size=512):
        for r in decode(batch, "train"):
            i = action(r["index"], len(menu))
            k = action(r["case"], len(cases))
            grid, m = menu[i]
            c = cases[k]
            q = r["trial"]
            j = int(q["load"] < 0) + 2 * int(q["cold"])
            assigned = study.candidate(base, grid, c)
            expected = study.d.Run(
                c[5], (-1) ** (j % 2) * c[6], bool(j // 2), plan["dt_ps"], plan["pitches"], c[4]
            )
            if (
                q != asdict(expected)
                or r["design"] != asdict(assigned)
                or r["motor"] != asdict(m)
                or r["controller"] != f"program-{i}"
                or r != motor.grade(r, base["gates"])
                or not np.isnan(credit[i, k, j])
                or not 0 <= r["credit"] <= 1.01
            ):
                raise ValueError("Repeated or inconsistent launch in the training game")
            credit[i, k, j] = r["credit"]
            passed[i, k, j] = not r["violations"]
    if not np.isfinite(credit).all():
        raise ValueError("Incomplete motor training game")
    return credit, passed


class MotorGame(Payoffs):
    """Each action selects two shaft positions, the torque bias and feedback gain."""

    rounds = 8192

    @classmethod
    def open(cls, folder, *, sha256):
        if not sha256:
            raise ValueError("Pin the Bevel Control manifest")
        return cls(*training(Snapshot(folder, sha256=sha256)))

    def __init__(self, credit, passed):
        self.credit = np.array(credit, dtype=float, copy=True)
        self.passed = np.array(passed, copy=True)
        if (
            self.credit.shape != SHAPE
            or self.passed.shape != SHAPE
            or self.passed.dtype != np.bool_
            or not np.isfinite(self.credit).all()
            or self.credit.min() < 0
            or self.credit.max() > 1.01
            or np.any(self.credit[~self.passed] != 0)
        ):
            raise ValueError("Expected credits and verdicts for all 5,184 training launches")
        cfg, self._base, self._menu, cases = menu_and_cases()
        self.cases = np.array(cases, dtype=float)
        self.designs = np.array(
            [[x, y, m.bias, m.gain] for (x, y, *_), m in self._menu], dtype=float
        )
        q = cfg["train"]["play"]
        n = len(cases)
        self.pairs = np.asarray(list(combinations(range(n), q["pair_size"])), dtype=np.int32)
        self.probability = np.full((len(self.pairs), n), (1 - q["weight"]) / n)
        self.probability[np.arange(len(self.pairs))[:, None], self.pairs] += (
            q["weight"] / q["pair_size"]
        )
        self.utility = 0.75 * self.credit.min(axis=2) + 0.25 * self.credit.mean(axis=2)
        self.game = self.utility @ self.probability.T
        for x in (
            self.cases,
            self.designs,
            self.pairs,
            self.probability,
            self.passed,
            self.credit,
            self.utility,
            self.game,
        ):
            x.setflags(write=False)

    def program(self, index, *, case=None):
        """Return a design in the specified installation and its fixed feedback law."""
        setup = [0] * 7 if case is None else self.cases[action(case, SHAPE[1])].tolist()
        grid, m = self._menu[action(index, SHAPE[0])]
        return study.candidate(self._base, grid, setup), m

    def play(self, designer, tester, rng):
        i = action(designer, len(self.designs))
        j = action(tester, len(self.pairs))
        k = int(rng.choice(len(self.cases), p=self.probability[j]))
        info = dict(
            case=k,
            pair=tuple(map(int, self.pairs[j])),
            passed=tuple(map(bool, self.passed[i, k])),
            **dict(zip(QUARTET, map(float, self.credit[i, k]), strict=True)),
        )
        return float(self.utility[i, k]), info
