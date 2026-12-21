"""A second contest on inertial trajectories that never enter static model selection."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from atompile.tasks import Example, seed
from nanollm.gears.bank import split_for
from nanollm.gears.kinetic import DUTY, GOALS, OFFSETS, STATES, Motions, assess
from nanollm.gears.moving import LOADS, SPEEDS
from nanollm.gears.surface import AXIAL, CLOCKS

from .arena import GEAR_ACTIONS, GEAR_INDEX, Payoffs, details, grid_for

CENTER = int(np.flatnonzero((OFFSETS == 0).all(axis=0)).item())
REQUESTS = {
    "delivery": "maximize load work per supplied work",
    "tracking": "minimize tracking error",
    "reaction": "minimize peak reaction",
}


@lru_cache(maxsize=10)
def recorded(mesh):
    return Motions.read(mesh)


def observation(data):
    state = STATES[data["state"]]
    if state != "completed" or not np.isfinite(data["delivery_fraction"]):
        return state if state != "completed" else "unresolved work balance"
    return (
        f"{state}, ratio {data['ratio_fraction']:.3f}, phase peak {data['peak_phase_teeth']:.3f} teeth, "
        f"reaction {data['peak_reaction_nn']:.2g} nN, closest r/σ {data['min_r_over_sigma']:.2f}, "
        f"work fraction {data['delivery_fraction']:.3f}"
    )


@dataclass(frozen=True)
class MovingBrief:
    mesh: str
    start: int
    stride: int
    axial_start: int
    axial_stride: int
    load: int
    pitch: int
    support: int
    goal: str
    trial: str = "220"

    def __post_init__(self):
        if (
            self.goal not in GOALS
            or self.pitch not in SPEEDS
            or self.load not in DUTY
            or not 0 < self.support < 500
            or self.stride not in (2, 3, 4)
            or self.axial_stride not in (1, 2)
            or not 1 <= self.start <= 23 - 4 * self.stride
            or not 1 <= self.axial_start <= 11 - 4 * self.axial_stride
            or self.trial not in GEAR_ACTIONS
        ):
            raise ValueError("Out-of-grid moving brief")
        split_for(self.mesh)

    @property
    def points(self):
        x, y, k = GEAR_INDEX
        return np.stack(
            (self.start + x * self.stride, self.axial_start + y * self.axial_stride, k), axis=1
        )

    def point(self, action):
        return tuple(map(int, self.points[GEAR_ACTIONS.index(action)]))

    def physical(self, action):
        i, j, k = self.point(action)
        return dict(
            mesh=self.mesh,
            span_angstrom=float(grid_for(self.mesh).span[i]),
            axial_angstrom=float(AXIAL[j]),
            clock=CLOCKS[k],
            load_pn_nm=self.load,
            pitch_ps=self.pitch,
        )

    def outcomes(self, motions=None):
        if motions is None:
            motions = recorded(self.mesh)
        if motions.mesh != self.mesh:
            raise ValueError("Mismatched moving observations")
        return motions.stress(self.points, self.load, self.pitch)

    def payoffs(self, motions=None):
        data = self.outcomes(motions)
        reward, ok, _ = assess(data, self.support, self.goal)
        return Payoffs(GEAR_ACTIONS, reward, ok, CENTER, GEAR_ACTIONS.index("220"))

    def prompt(self, trial):
        grid = grid_for(self.mesh)
        a, b = grid.mesh.driver, grid.mesh.follower
        step = grid.span[1] - grid.span[0]
        overload = LOADS[LOADS.index(self.load) + 1]
        return (
            f"Drive {self.mesh}. Hydrocarbon {a.teeth} to {b.teeth} teeth, radii {a.radius:.2f} and {b.radius:.2f} Å. "
            f"Warm start, {self.pitch:g} ps per pitch, viscous load {self.load:+d} pN nm.\n"
            f"Track the intended gear ratio within 5%, keep reaction under {self.support} nN and {REQUESTS[self.goal]}. "
            f"Allow ±{step:.2f} Å spacing, ±1 Å axial error, {overload:+d} pN nm overload and both 18 and 54 ps per pitch.\n"
            f"Trial {self.trial} at nominal settings {observation(trial)}.\n"
            f"Return XYZ. X=0..4 sets spacing {grid.span[self.start]:.2f}+{step * self.stride:.2f}X Å. "
            f"Y=0..4 sets axial offset {AXIAL[self.axial_start]:g}+{self.axial_stride}Y Å. "
            "Z=0,1,2 indexes follower tooth offsets 0,1,3."
        )

    def example(self, motions=None):
        if motions is None:
            motions = recorded(self.mesh)
        game = self.payoffs(motions)
        trial = motions.nominal(self.point(self.trial), self.load, self.pitch)
        return Example(
            split_for(self.mesh),
            "mesh/" + self.mesh,
            "drive",
            "moore",
            self.mesh,
            (),
            self.prompt(trial),
            game.actions,
            game.teacher,
            details(self),
        )


def game_for(example):
    if example.task != "drive":
        from .arena import game_for as static_game

        return static_game(example)
    brief = MovingBrief(**json.loads(example.details))
    if example.object != brief.mesh or example.split != split_for(brief.mesh):
        raise ValueError("Mismatched moving brief")
    return brief.payoffs()


def draw(mesh, role, count, namespace):
    if role not in ("train", "play", "validation", "test") or split_for(mesh) != (
        "train" if role == "play" else role
    ):
        raise ValueError("Wrong pair split")
    source = random.Random(seed(f"{namespace}/{role}/{mesh}"))
    seen = set()
    for _ in range(count * 40):
        step = source.choice([2, 3, 4])
        dz = source.choice([1, 2])
        brief = MovingBrief(
            mesh,
            source.randint(1, 23 - 4 * step),
            step,
            source.randint(1, 11 - 4 * dz),
            dz,
            source.choice(DUTY),
            int(source.choice(SPEEDS)),
            source.choice([4, 6, 8, 10, 12, 16, 20, 24]),
            source.choice(GOALS),
        )
        identity = details(brief)
        if identity in seen:
            continue
        if role in ("train", "play") and (seed("plays/" + identity) % 2 == 0) != (role == "play"):
            continue
        seen.add(identity)
        yield brief
        if len(seen) == count:
            return
    raise ValueError("Ran out of moving briefs")
