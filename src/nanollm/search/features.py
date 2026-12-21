"""Geometry and requested conditions available before any new simulation."""

from __future__ import annotations

import math
import re
from functools import cache

import numpy as np

from nanollm.gears.kinetic import GOALS as MOVING_GOALS
from nanollm.gears.surface import AXIAL
from nanollm.geometry import Tube
from nanollm.posttrain.arena import (
    GEAR_ACTIONS,
    GEAR_INDEX,
    GOALS,
    grid_for,
    sleeve_choices,
)

# The first three channels locate each candidate for the history model.
COLUMNS = (
    "separation",
    "length_or_offset",
    "register",
    "bearing",
    "static",
    "moving",
    "x",
    "y",
    "k0",
    "k1",
    "k2",
    "teeth_driver",
    "teeth_follower",
    "radius_a",
    "radius_b",
    "ratio",
    "distance_past_rims",
    "axial_abs",
    "load",
    "direction",
    "allowed_reaction",
    "pitch",
    "radial_tol",
    "axial_tol",
    "priority0",
    "priority1",
    "priority2",
    "reference_ok",
    "reference_ratio",
    "reference_clearance",
    "reference_force",
    "reference_phase",
    "reference_scatter",
    "reference_ripple",
    "reference_work",
    "reference_collided",
    "reference_slipped",
    "log_mass_weight",
    "overload",
    "sleeve_mass",
    "sleeve_radius",
    "shaft_armchair",
    "sleeve_armchair",
    "same_rim",
    "gcd",
    "shaft_length",
    "wall_distance",
    "overlap",
    "step_x",
    "step_y",
)
IX = {key: i for i, key in enumerate(COLUMNS)}
WIDTH = len(COLUMNS)
NUMBER = re.compile(r"[+-]?(?:\d+\.\d*|\d+)(?:[eE][+-]?\d+)?")


def reference(prompt, moving):
    """Read only the rounded single reference observation printed in the prompt."""
    line = next(s for s in prompt.splitlines() if s.startswith("Trial "))
    if moving:
        tail = line.split("nominal settings ", 1)[1]
        if not tail.startswith("completed"):
            return dict(
                reference_collided=tail.startswith("collision"),
                reference_slipped=tail.startswith("slipped"),
            )
        ratio, phase, force, closest, delivery = map(float, NUMBER.findall(tail))
        return dict(
            reference_ok=1,
            reference_ratio=ratio,
            reference_phase=phase * 3,
            reference_force=math.log1p(max(0, force)) / 3,
            reference_clearance=closest,
            reference_work=delivery,
        )
    tail = line.split("has engagement ", 1)[1]
    eq, gap, reaction, peak, sd, ripple = map(float, NUMBER.findall(tail))
    return dict(
        reference_ok=eq,
        reference_clearance=gap,
        reference_phase=peak * 3,
        reference_force=math.log1p(max(0, reaction)) / 3,
        reference_scatter=sd * 10,
        reference_ripple=math.log1p(max(0, ripple)) / 3,
    )


@cache
def shaft_inputs(shaft):
    spec = Tube.parse(shaft)
    _, moves = sleeve_choices(spec)
    b = list(moves.values())
    x, y, k = np.array([list(map(int, key)) for key in moves]).T
    length = np.array([v.sleeve.span for v in b])
    gap = np.array([v.gap for v in b])
    return tuple(moves), dict(
        x=x / 2 - 1,
        y=y / 2 - 1,
        k0=k == 0,
        k1=k == 1,
        k2=k == 2,
        separation=(gap - 3.4) * 3,
        length_or_offset=(length - 12) / 6,
        register=k - 1,
        bearing=1,
        radius_a=spec.radius / 10,
        sleeve_mass=np.log1p([v.sleeve.size / 250 for v in b]),
        sleeve_radius=[v.sleeve.radius / 10 for v in b],
        shaft_armchair=spec.kind == "A",
        sleeve_armchair=[v.sleeve.kind == "A" for v in b],
        same_rim=[v.sleeve.kind == spec.kind for v in b],
        gcd=[math.log2(math.gcd(v.sleeve.n, spec.n)) / 4 for v in b],
        shaft_length=spec.span / 20,
        wall_distance=np.abs(gap - 3.4) * 3,
        overlap=np.minimum(length, spec.span) / 20,
    )


@cache
def gear_inputs(mesh):
    grid = grid_for(mesh)
    a, b = grid.mesh.driver, grid.mesh.follower
    return grid.span, dict(
        teeth_driver=a.teeth / 16,
        teeth_follower=b.teeth / 16,
        radius_a=a.radius / 50,
        radius_b=b.radius / 50,
        ratio=a.teeth / b.teeth,
    )


def geometry(request):
    """The public request contains no teacher, future measurements or stress labels."""
    b = request.brief
    if request.task == "bearing":
        actions, shape = shaft_inputs(b.shaft)
        if actions != request.actions:
            raise ValueError("Unexpected sleeve codes")
        features = dict(
            **shape,
            load=b.load_tenths / 45,
            log_mass_weight=math.log1p(b.mass_weight / 10),
            overload=b.overload_percent / 50,
        )
    else:
        if request.actions != GEAR_ACTIONS or request.task not in ("drive", "gear"):
            raise ValueError("Unexpected gear codes")
        moving = request.task == "drive"
        goals = MOVING_GOALS if moving else GOALS
        x, y, k = GEAR_INDEX
        i = b.start + b.stride * x
        j = b.axial_start + b.axial_stride * y
        span, shape = gear_inputs(b.mesh)
        features = dict(
            **shape,
            **reference(request.prompt, moving),
            static=not moving,
            moving=moving,
            x=x / 2 - 1,
            y=y / 2 - 1,
            k0=k == 0,
            k1=k == 1,
            k2=k == 2,
            separation=(i - 12) / 6,
            length_or_offset=AXIAL[j] / 3,
            register=k - 1,
            distance_past_rims=(span[i] - 50 * (shape["radius_a"] + shape["radius_b"])) / 6,
            axial_abs=abs(AXIAL[j]) / 3,
            load=math.log(abs(b.load) / 360),
            direction=np.sign(b.load),
            allowed_reaction=math.log(b.support / 8),
            pitch=b.pitch / 54 if moving else 0,
            radial_tol=(1 if moving else b.radial_error) * (span[1] - span[0]) * 2,
            axial_tol=(1 if moving else b.axial_error) / 2,
            step_x=b.stride / 4,
            step_y=b.axial_stride / 2,
            **{f"priority{index}": b.goal == goal for index, goal in enumerate(goals)},
        )
    matrix = np.zeros((len(request.actions), WIDTH), dtype=np.float32)
    for name, value in features.items():
        matrix[:, IX[name]] = value
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite public observation")
    return np.clip(matrix, -5, 5)
