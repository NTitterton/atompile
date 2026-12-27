"""A fabrication move, a continuous disturbance and four direct launches."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import digest
from nanollm.gears import beam, joint, joint_trials, tandem, turn_live
from nanollm.gears.mount_report import verify_trial
from nanollm.gears.parts import Mesh

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs/rivals.json"
PIN = "393dc3ed6efa7cfc0f4e2cfbc2d448962d310bb4dd089f8a410c4b1d458defe3"
RUNS = Path("runs/rivals")
MODES = ((1, False), (-1, False), (1, True), (-1, True))


@lru_cache(maxsize=1)
def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Changed rivals protocol")
    return json.loads(CONFIG.read_bytes())


def bounded(x, bounds):
    return type(x) in (int, float) and math.isfinite(x) and bounds[0] <= x <= bounds[1]


@dataclass(frozen=True, slots=True)
class Build:
    driver: int
    follower: int
    span: float
    axial: float
    clock: int

    def __post_init__(self):
        spec = settings()["design"]
        joint.checked((self.driver, self.follower))
        if not (
            bounded(self.span, spec["span"])
            and bounded(self.axial, spec["axial"])
            and type(self.clock) is int
            and self.clock in range(spec["clock"])
        ):
            raise ValueError("Mounting outside design limits")

    @property
    def program(self):
        return [self.driver, self.follower, float(self.span), float(self.axial), self.clock]

    def intact(self):
        return Build(0, 0, self.span, self.axial, self.clock)


def openings():
    return [Build(*v) for v in settings()["design"]["start"]]


@dataclass(frozen=True, slots=True)
class Installation:
    """A single point in the challenge domain, in normalized units."""

    start: int
    span: float
    axial: float
    load: float
    pitch: float
    diameter: float

    def __post_init__(self):
        n = settings()["tolerance"]["start_teeth"]
        if (
            type(self.start) is not int
            or self.start not in range(n)
            or any(not bounded(x, (-1, 1)) for x in self.vector[1:])
        ):
            raise ValueError("Challenge outside disturbance bounds")

    @property
    def vector(self):
        return [self.start, self.span, self.axial, self.load, self.pitch, self.diameter]

    def trials(self):
        duty = settings()["duty"]
        bounds = settings()["tolerance"]
        return [
            dict(
                start=self.start,
                span_delta=self.span * bounds["span_angstrom"],
                axial_delta=self.axial * bounds["axial_angstrom"],
                pitch_ps=duty["pitch"] + self.pitch * bounds["pitch_ps"],
                load_pn_nm=sign * (duty["load"] + self.load * bounds["load_pn_nm"]),
                scale=1 + self.diameter * bounds["diameter"],
                cold=cold,
            )
            for sign, cold in MODES
        ]


def draw(seed, *keys, count):
    if type(count) is not int or count < 1:
        raise ValueError("Expected a positive sample count")
    rng = np.random.default_rng([seed, *keys])
    n = settings()["tolerance"]["start_teeth"]
    values = rng.uniform(-1.0, 1.0, (count, 5))
    starts = rng.integers(0, n, count)
    return [Installation(int(start), *v.tolist()) for start, v in zip(starts, values, strict=True)]


def offered(seed, step):
    return [
        draw(seed, 0, step, i, count=settings()["training"]["offers"])
        for i in range(len(openings()))
    ]


def panel(stage):
    cfg = settings()[stage]
    if stage in ("refine", "endurance"):
        return panel("test")[: cfg["installations"]]
    if stage not in ("test", "validation"):
        raise ValueError("No fixed panel for this stage")
    return draw(cfg["seed"], 1, count=cfg["installations"])


@lru_cache(maxsize=96)
def driver(code, start):
    rotor = joint.parts_bank()[0][code].part
    return beam.reorient(rotor, rotor.period * start) if start else rotor


def placement(build, stress):
    # A positive start advances the driver by that many pitches. Retain the
    # relative tooth register by backing up the follower the same number.
    mesh = Mesh(driver(build.driver, stress.start), joint.parts_bank()[1][build.follower].part)
    return mesh, tandem.Mount(build.span, build.axial, (build.clock - stress.start) % 16)


def check(build, stress, mode, records):
    expected = joint.pair((build.driver, build.follower))
    duty = settings()["duty"]
    brief = SimpleNamespace(**duty)
    mesh, _ = placement(build, stress)
    if len(records) != 4 or mesh.follower is not expected.follower:
        raise ValueError("Incomplete or different launch group")
    for row, case in zip(records, stress.trials(), strict=True):
        if (
            row["status"] not in ("unseated", "completed", "slipped", "collision")
            or any(type(v) is float and not math.isfinite(v) for v in row.values())
            or row["status"] != "unseated"
            and (
                row["mesh"] != mesh.key
                or min(row["peak_reaction_nn"], row["min_r_over_sigma"], row["peak_phase_teeth"])
                < 0
            )
        ):
            raise ValueError("Changed gears or nonphysical reading")
        verify_trial(row, build.program, case, mode, duty)
        failed = turn_live.failures(row, brief)
        if (
            bool(failed) == row["admissible"]
            or row["failed"] != failed
            or row["credit"] != (0.0 if failed else row["delivery_fraction"])
        ):
            raise ValueError("Inconsistent reaction, clearance or delivery grade")
    return records


def launch(build, stress, mode, index):
    case = stress.trials()[index]
    mesh, mount = placement(build, stress)
    brief = SimpleNamespace(**settings()["duty"])
    m = tandem.evaluate(mesh, mount, brief, case, pitches=mode["pitches"], dt=mode["dt"])
    failed = turn_live.failures(m, brief)
    return dict(**m, failed=failed, credit=0.0 if failed else m["delivery_fraction"])


def matches(pool, builds, stresses, mode):
    pairs = list(zip(builds, stresses, strict=True))
    work = [pool.submit(launch, b, s, mode, i) for b, s in pairs for i in range(4)]
    return [
        check(b, s, mode, [task.result() for task in work[4 * i : 4 * i + 4]])
        for i, (b, s) in enumerate(pairs)
    ]


def grade(records, *, training=False):
    score = float(joint_trials.utility([v["credit"] for v in records]))
    if training:
        score += settings()["training"]["shaping"] * sum(v["utility"] for v in records) / 4.0
    return score


def report(records):
    return dict(
        grade=grade(records),
        passed=sum(v["admissible"] for v in records),
        mean_credit=sum(v["credit"] for v in records) / 4,
        training=grade(records, training=True),
    )


def pack(build, stress, results):
    return dict(
        build=build.program, stress=asdict(stress), measurements=results, summary=report(results)
    )


def unpack(row, mode):
    build = Build(*row["build"])
    stress = Installation(**row["stress"])
    records = check(build, stress, mode, row["measurements"])
    if row != pack(build, stress, records):
        raise ValueError("Changed game summaries")
    return build, stress, records
