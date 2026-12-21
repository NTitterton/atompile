"""Shared, symmetric design-game environment. The public observation never includes labels."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.tasks import Example
from nanollm.catalog import REGISTERS, SLEEVES, choices, split_for
from nanollm.dataset import load_results
from nanollm.gears.bank import LOADS, METRICS, SIGNED, load_mesh
from nanollm.gears.bank import split_for as mesh_split
from nanollm.gears.parts import Mesh
from nanollm.gears.surface import AXIAL, CLOCKS, Grid
from nanollm.geometry import Bearing, Tube

DATA = Path("artifacts/atompile")
GOALS = ("smooth", "precision", "support")
POSITION = np.arange(5)
STRESS = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1)
GEAR_ACTIONS = tuple(f"{x}{y}{z}" for x in range(5) for y in range(5) for z in range(len(CLOCKS)))
GEAR_INDEX = np.array([list(map(int, code)) for code in GEAR_ACTIONS], dtype=int).T


def details(brief):
    return json.dumps(asdict(brief), sort_keys=True, allow_nan=False, separators=(",", ":"))


def duel(left, right):
    """Zero sum. A win matters and a larger margin gives a stronger gradient."""
    gap = np.asarray(left) - np.asarray(right)
    reward = 0.5 * np.sign(gap) + 0.5 * np.tanh(3 * gap)
    return reward, -reward


@dataclass(frozen=True)
class Payoffs:
    actions: tuple[str, ...]
    scenario: np.ndarray
    feasible: np.ndarray
    center: int
    baseline: int

    def __post_init__(self):
        if (
            self.scenario.shape[0] != len(self.actions)
            or self.feasible.shape != self.scenario.shape
            or self.scenario.ndim != 2
            or not 0 <= self.center < self.scenario.shape[1]
            or not 0 <= self.baseline < len(self.actions)
            or not np.isfinite(self.scenario).all()
        ):
            raise ValueError("Invalid payoff table")

    @property
    def nominal(self):
        return self.scenario[:, self.center]

    @property
    def robust(self):
        # The contest uses the same complete stress suite for both players.
        return (
            0.25 * self.nominal
            + 0.25 * self.scenario.mean(axis=1)
            + 0.50 * self.scenario.min(axis=1)
        )

    @property
    def teacher(self):
        return self.actions[int(self.nominal.argmax())]

    def play(self, left, right):
        i, j = self.actions.index(left), self.actions.index(right)
        return duel(*self.robust[[i, j]])


def evaluate_mesh(values, load, ratio, goal, support):
    """Screening constraints are conservative engineering choices, not measured failure limits."""
    if values.shape[-1] != len(METRICS) or goal not in GOALS or support <= 0:
        raise ValueError("Invalid mesh score inputs")
    eq, gap, force, edge, peak, scatter, jump, rms, torque, positive = np.moveaxis(values, -1, 0)
    # The first four ratios and the phase limits are dimensionless. The margin
    # excludes minima on the edge of the searched tooth interval.
    costs = [
        1 - eq,
        np.maximum(0, 0.72 - gap) / 0.08,
        np.maximum(0, force / support - 1),
        np.maximum(0, 1 - edge / 0.13),
        np.maximum(0, peak / 0.32 - 1),
        np.maximum(0, jump / 0.15 - 1),
    ]
    error = np.sum(np.stack(costs), axis=0)
    ok = error <= 0
    torque_ratio = torque / (np.abs(load) * ratio)
    components = np.stack(
        [
            np.log1p(np.minimum(50, rms)) + 0.3 * np.log1p(torque_ratio) + 1 - positive,
            np.log1p(scatter / 0.025) + np.log1p(peak / 0.2) * 0.25,
            np.log1p(force / support) + np.maximum(0.82 - gap, 0) * 2,
        ]
    )
    weights = np.array(
        {
            "smooth": (0.70, 0.15, 0.15),
            "precision": (0.15, 0.70, 0.15),
            "support": (0.15, 0.15, 0.70),
        }[goal]
    )
    cost = np.einsum("i,i...->...", weights, components)
    quality = np.exp(-cost)
    # Invalid designs always score below feasible ones. A continuous penalty
    # gives feedback even in briefs for which no action survives every stressor.
    return np.where(ok, quality, -0.1 - 0.8 * np.tanh(error) - 0.1 * (1 - quality)), ok


@dataclass(frozen=True)
class GearBrief:
    mesh: str
    start: int
    stride: int
    axial_start: int
    axial_stride: int
    load: int
    support: int
    goal: str
    radial_error: int = 1
    axial_error: int = 1

    def __post_init__(self):
        if (
            abs(self.load) not in LOADS[1:-1]
            or self.support <= 0
            or self.goal not in GOALS
            or self.stride not in (2, 3, 4)
            or self.axial_stride not in (1, 2)
            or self.radial_error not in (1, 2)
            or self.axial_error not in (1, 2)
            or not self.radial_error <= self.start <= 24 - 4 * self.stride - self.radial_error
            or not self.axial_error
            <= self.axial_start
            <= 12 - 4 * self.axial_stride - self.axial_error
        ):
            raise ValueError("Brief or stressor outside the gear grid")
        mesh_split(self.mesh)

    def point(self, action):
        if action not in GEAR_ACTIONS:
            raise ValueError("Invalid gear program")
        x, y, z = map(int, action)
        return self.start + x * self.stride, self.axial_start + y * self.axial_stride, z

    def physical(self, action):
        i, j, k = self.point(action)
        grid = grid_for(self.mesh)
        return dict(
            mesh=self.mesh,
            span_angstrom=float(grid.span[i]),
            axial_angstrom=float(AXIAL[j]),
            clock=CLOCKS[k],
            load_pn_nm=self.load,
        )

    def payoffs(self, table):
        x, y, z = GEAR_INDEX
        rx, rz, tl = STRESS
        a = self.start + self.stride * x[:, None] + self.radial_error * rx
        b = self.axial_start + self.axial_stride * y[:, None] + self.axial_error * rz
        loads = SIGNED.index(self.load) + tl
        field = table[z[:, None], a, b, loads]
        ratio = grid_for(self.mesh).mesh.ratio
        values, valid = evaluate_mesh(
            field, np.asarray(SIGNED)[loads], ratio, self.goal, self.support
        )
        return Payoffs(GEAR_ACTIONS, values, valid, 13, GEAR_ACTIONS.index("220"))

    def example(self, table):
        """A central reference is one known measurement, available equally to every policy."""
        grid = grid_for(self.mesh)
        step = grid.span[1] - grid.span[0]
        a, b = grid.mesh.driver, grid.mesh.follower
        i, j, k = self.point("220")
        data = table[k, i, j, SIGNED.index(self.load)]
        eq, gap, force, _, peak, scatter, _, rms, _, _ = data
        goal = {
            "smooth": "minimize input torque ripple",
            "precision": "minimize transmission error",
            "support": "minimize bearing reaction",
        }[self.goal]
        prompt = (
            f"Mesh {self.mesh} hydrocarbon gears. Driver {a.teeth} teeth, radius {a.radius:.2f} Å. "
            f"Follower {b.teeth} teeth, radius {b.radius:.2f} Å.\n"
            f"Output load {self.load:+d} pN nm. Stay engaged below {self.support} nN reaction and {goal}.\n"
            f"Allow ±{step * self.radial_error:.2f} Å spacing and ±{self.axial_error} Å axial error.\n"
            f"Trial 220 has engagement {eq:.2f}, closest r/σ {gap:.2f}, peak reaction {force:.2g} nN, "
            f"phase peak {peak:.2f} and SD {scatter:.3f} teeth, relative torque ripple {rms:.2g}.\n"
            f"Return XYZ. X=0..4 sets spacing {grid.span[self.start]:.2f}+{step * self.stride:.2f}X Å. "
            f"Y=0..4 sets axial offset {AXIAL[self.axial_start]:g}+{self.axial_stride}Y Å. "
            "Z=0,1,2 indexes follower tooth offsets 0,1,3."
        )
        game = self.payoffs(table)
        return Example(
            mesh_split(self.mesh),
            "mesh/" + self.mesh,
            "gear",
            "moore",
            self.mesh,
            (),
            prompt,
            game.actions,
            game.teacher,
            details(self),
        )


@lru_cache
def grid_for(mesh):
    return Grid(Mesh.parse(mesh), 0)


@lru_cache(maxsize=32)
def measured(mesh, dest=DATA):
    return load_mesh(dest / "gears", mesh)


@lru_cache(maxsize=3)
def bearing_bank(split, dest=DATA):
    return load_results(dest, split)


@lru_cache(maxsize=64)
def sleeve_choices(shaft):
    """The first digit picks a radius, the next a length and the third the register."""
    options = list(choices(shaft))
    radii = sorted({(b.sleeve.kind, b.sleeve.n) for b in options})
    if len(radii) > 10:
        raise ValueError("Too many radii for this design language")
    moves = {}
    for b in options:
        if b.register == REGISTERS[-1]:
            continue
        kind, n = b.sleeve.kind, b.sleeve.n
        x, y, z = (
            radii.index((kind, n)),
            SLEEVES[kind].index(b.sleeve.bands),
            REGISTERS.index(b.register),
        )
        moves[f"{x}{y}{z}"] = b
    return radii, moves


@lru_cache(maxsize=128)
def sleeve_metrics(shaft, dest):
    bank = bearing_bank(split_for(shaft), dest)
    _, moves = sleeve_choices(shaft)
    values = []
    for b in moves.values():
        scenarios = []
        for reg in [b.register, REGISTERS[REGISTERS.index(b.register) + 1]]:
            observation = bank[Bearing(shaft, b.sleeve, reg)]
            scenarios.append(
                [
                    b.sleeve.size,
                    observation.peak_torque_pn_nm,
                    observation.support_nn,
                    observation.retained,
                ]
            )
        values.append(scenarios)
    return np.asarray(values)


@dataclass(frozen=True)
class BearingBrief:
    shaft: str
    load_tenths: int
    mass_weight: int
    overload_percent: int

    def __post_init__(self):
        if (
            not 5 <= self.load_tenths <= 90
            or not 1 <= self.mass_weight <= 40
            or not 0 <= self.overload_percent <= 50
        ):
            raise ValueError("Invalid bearing conditions")
        Tube.parse(self.shaft)

    def physical(self, action):
        shaft = Tube.parse(self.shaft)
        _, moves = sleeve_choices(shaft)
        if action not in moves:
            raise ValueError("Invalid sleeve program")
        return dict(bearing=moves[action].key, load_nn=self.load_tenths / 10)

    def payoffs(self, dest=DATA):
        shaft = Tube.parse(self.shaft)
        _, moves = sleeve_choices(shaft)
        v = sleeve_metrics(shaft, dest)
        mass, torque, support, retained = np.moveaxis(v, -1, 0)
        load = (self.load_tenths / 10) * np.array([1.0, 1.0 + self.overload_percent / 100])
        # Both overloading and drift are tested, separately and together.
        ok = (retained[:, :, None] > 0) & (support[:, :, None] >= load)
        cost = np.log1p(torque / 0.25) + self.mass_weight / 10 * np.log1p(mass / 250)
        quality = np.exp(-0.5 * cost)
        penalty = np.where(
            retained[:, :, None] > 0,
            -0.05 - 0.8 * np.clip(1.0 - support[:, :, None] / load, 0, 1),
            -1.0,
        )
        values = np.where(ok, quality[:, :, None], penalty)
        base = min(
            range(len(moves)),
            key=lambda i: (
                abs(list(moves.values())[i].gap - 3.4),
                -list(moves.values())[i].sleeve.bands,
                list(moves.values())[i].register,
            ),
        )
        return Payoffs(
            tuple(moves), values.reshape(len(moves), -1), ok.reshape(len(moves), -1), 0, base
        )

    def example(self, dest=DATA):
        shaft = Tube.parse(self.shaft)
        radii, _ = sleeve_choices(shaft)
        options = " ".join(
            f"{j}={k}{n}({Tube(k, n, 4).radius - shaft.radius:.2f})"
            for j, (k, n) in enumerate(radii)
        )
        prompt = (
            f"Design a hydrogen-terminated nanotube bearing. Shaft {shaft.key}, radius {shaft.radius:.3f} Å. "
            f"Support {self.load_tenths / 10:.1f} nN laterally, allow {self.overload_percent}% overload and 0.35 Å positive axial drift.\n"
            f"Minimize log(1+torque/0.25 pN nm)+{self.mass_weight / 10:.1f} log(1+sleeve atoms/250).\n"
            f"Return XYZ. X chooses the sleeve with wall gap in Å in parentheses. {options}.\n"
            "Y=0..4 sets A bands 6,8,10,12,14 or Z bands 4,5,6,7,8. Z=0..2 sets register 0,0.35,0.70 Å."
        )
        game = self.payoffs(dest)
        return Example(
            split_for(shaft),
            "shaft/" + self.shaft,
            "bearing",
            "airebo",
            self.shaft,
            (),
            prompt,
            game.actions,
            game.teacher,
            details(self),
        )


def decode(example):
    cls = {"gear": GearBrief, "bearing": BearingBrief}[example.task]
    return cls(**json.loads(example.details))


def game_for(example, dest=DATA):
    brief = decode(example)
    if isinstance(brief, GearBrief):
        return brief.payoffs(measured(brief.mesh, dest))
    return brief.payoffs(dest)
