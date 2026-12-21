"""Public 90-degree service conditions and paired runs for the placement game."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from atompile.fetch import digest
from nanollm.gears.tournament import fingerprint

from . import dynamics as d
from . import geometry as g
from . import service, shafts

CONFIG = Path("configs/bevel.json")
PIN = "b1da0efc5541866a3a99b3afeaadb8d3b247089e944ff42db9543f30b85d6846"
STAGES = ("diagnostic", "training", "validation", "testing", "cold", "duration", "refinement")


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed right-angle comparison")
    cfg = json.loads(CONFIG.read_text())
    if (
        cfg["source"] != g.RAW
        or cfg["supports"] != shafts.PIN
        or cfg["checks"] != digest(Path("reports/bevel-checks.json"))
    ):
        raise ValueError("Different supports or contact check")
    return cfg


def designs(cfg):
    q = cfg["grid"]
    outward = q["outward_angstrom"]
    return list(
        product(outward, outward, q["lateral_angstrom"], q["output_index"], range(q["input_count"]))
    )


def conditions(cfg, stage):
    if stage not in STAGES:
        raise ValueError("Unknown experiment")
    if stage == "diagnostic":
        s = cfg[stage]
        return [[0, 0, 0, 0, 0, p, t] for p, t in zip(s["pitch_ps"], s["load_pn_nm"], strict=True)]
    if stage == "training":
        return cfg[stage]["conditions"]
    if stage in {"cold", "duration", "refinement"}:
        shared = conditions(cfg, "testing")
        return [shared[i] for i in cfg[stage]["indices"]]
    s = cfg[stage]
    params = cfg["randomized"]
    gen = np.random.Generator(np.random.PCG64(s["seed"]))
    return [
        [
            int(gen.integers(low, high + 1)) / scale
            for (low, high), scale in zip(params["bounds"], params["denominators"], strict=True)
        ]
        for _ in range(s["cases"])
    ]


def choices(cfg, stage, previous=None):
    grid = designs(cfg)
    ref = grid.index(tuple(cfg["reference"]))
    if stage == "diagnostic":
        return {"original": -1, "reference": ref}
    if stage == "training":
        return {str(i): i for i in range(len(grid))}
    if stage not in STAGES or not previous or previous["protocol"] != PIN:
        raise ValueError("Missing committed design selection")
    if stage == "validation":
        if previous["stage"] != "training":
            raise ValueError("Require the development choices")
        return {str(i): i for i in previous["shortlist"]}
    if previous["stage"] != "validation":
        raise ValueError("Require the validation selection")
    winner = previous["winner"]
    others = {
        "reference": ref,
        "mean": previous["mean"],
        "zero_input": winner - winner % cfg["grid"]["input_count"],
    }
    return dict(selected=winner, **{k: others[k] for k in cfg[stage]["controls"]})


def candidate(cfg, index, setup):
    x, y, z, phase, *_ = setup
    a, b, lateral, j, i = index
    return d.Design(
        g.Mount(a + x, b + y, lateral + z),
        phase,
        i / cfg["grid"]["input_count"],
        j / cfg["grid"]["output_denominator"],
    )


@dataclass(frozen=True)
class Job:
    indices: tuple
    options: tuple
    case: int
    setup: tuple
    trial: d.Run

    def contract(self):
        return json.loads(json.dumps(asdict(self)))

    def program(self, cfg, i=0):
        return candidate(cfg, self.options[i], self.setup)


def jobs(cfg, stage, previous=None):
    grid = designs(cfg)
    group = cfg["grid"]["input_count"]
    slots = sorted(set(choices(cfg, stage, previous).values()))
    if not slots or any(
        type(i) is not int or i < (-1 if stage == "diagnostic" else 0) or i >= len(grid)
        for i in slots
    ):
        raise ValueError("Invalid study choices")
    batches = (
        [slots[i : i + group] for i in range(0, len(slots), group)]
        if stage == "training"
        else [[i] for i in slots]
    )
    cases = conditions(cfg, stage)
    for indices in batches:
        options = tuple(tuple(cfg["original"]) if i == -1 else grid[i] for i in indices)
        if len({x[:4] for x in options}) != 1:
            raise ValueError("Only the drive tube can be reused")
        for k, c in enumerate(cases):
            for dt, sign in product(cfg[stage]["dt_ps"], (1, -1)):
                trial = d.Run(
                    c[-2], sign * c[-1], stage == "cold", dt, cfg[stage]["pitches"], c[-3]
                )
                yield Job(tuple(indices), options, k, tuple(c), trial)


def simulate(job, cfg, support):
    sim = d.solve(job.program(cfg), job.trial, support)
    rows = []
    for i, index in enumerate(job.indices):
        design = job.program(cfg, i)
        moved = service.register(sim, design.input_tube, support)
        if moved.design != design:
            raise ValueError("Wrong indexed bearing")
        summary = service.grade(d.summarize(moved), cfg["gates"])
        rows.append(dict(index=index, case=job.case, **summary))
    return rows


def row_check(job, i, row, cfg):
    trial = job.trial
    elapsed = trial.end / trial.steps
    if (
        row["index"] != job.indices[i]
        or row["case"] != job.case
        or row["trial"] != asdict(trial)
        or row["design"] != asdict(job.program(cfg, i))
        or row["dt_ps"] != elapsed
        or not 0 <= row["steps"] <= trial.steps
        or abs(elapsed * row["steps"] - row["elapsed_ps"]) > 1.0e-9
        or row["status"] not in ("completed", "collision", "slipped")
        or (row["status"] == "completed" and row["steps"] != trial.steps)
        or service.grade(row, cfg["gates"]) != row
    ):
        raise ValueError("Different launch conditions or grade")
    residual = row["net_ev"] - row["load_ev"] - row["change_ev"]
    denom = row["motor_positive_ev"] + max(0.0, -row["change_ev"])
    if (
        min(row["load_ev"], row["motor_positive_ev"], *row["peak_nn"].values()) < 0
        or abs(residual - row["residual_ev"]) > 1.0e-9
        or abs(
            abs(residual)
            / max(row["motor_positive_ev"], row["load_ev"], abs(row["change_ev"]), 1.0e-8)
            - row["relative_error"]
        )
        > 1.0e-10
        or abs((row["load_ev"] / denom if denom else 0) - row["delivery"]) > 1.0e-10
    ):
        raise ValueError("Inconsistent work")


def reviewed(job, rows, cfg):
    invariant = (
        "trial",
        "case",
        "status",
        "steps",
        "ratio",
        "phase_teeth",
        "r_over_sigma",
        "load_ev",
    )
    if len(rows) != len(job.indices):
        raise ValueError("Missing indexed designs")
    for i, row in enumerate(rows):
        row_check(job, i, row, cfg)
        if any(row[k] != rows[0][k] for k in invariant) or any(
            row["peak_nn"][k] != rows[0]["peak_nn"][k] for k in ("mesh", "shaft_b", "guide_b")
        ):
            raise ValueError("Input shaft changed output motion")
    return fingerprint(rows)
