"""Read a placement question from its text alone and decode every offered pose."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .turn_arrays import CODES

REQUESTS = (
    "maximize load work per supplied work",
    "minimize tracking error",
    "minimize peak reaction",
)
GEARS = ("P", "B", "S")  # A helix (H) is the remaining category.
POSITIONS = np.asarray([[int(t) for t in s] for s in CODES], dtype=np.int16)
POSITIONS.setflags(write=False)
PATTERN = re.compile(
    r"Drive ([PBSH]\d+)-([PBSH]\d+)\. Hydrocarbon (\d+) to (\d+) teeth, radii ([.\d]+) and ([.\d]+) Å\. "
    r"Warm start, (\d+) ps per pitch, viscous load ([-+]\d+) pN nm\.\n"
    r"Track the intended gear ratio within 5%, keep reaction under (\d+) nN and ([a-z ]+)\. "
    r"Allow ±(0\.\d+) Å spacing, ±1 Å axial error, ([-+]\d+) pN nm overload and both 18 and 54 ps per pitch\.\n"
    r"Trial 220 at nominal settings ([^\n]+)\.\n"
    r"Return XYZ\. X=0\.\.4 sets spacing ([\d.]+)\+([\d.]+)X Å\. "
    r"Y=0\.\.4 sets axial offset (-?\d+)\+(\d+)Y Å\. "
    r"Z=0,1,2 indexes follower tooth offsets 0,1,3\."
)
TRIAL = re.compile(
    r"completed, ratio ([-.\d]+), phase peak ([.\d]+) teeth, reaction ([-.+e\d]+) nN, closest r/σ ([.\d]+), work fraction ([-.\d]+)"
)
REQUEST_FEATURES = (
    "input_P",
    "input_B",
    "input_S",
    "output_P",
    "output_B",
    "output_S",
    "input_teeth",
    "output_teeth",
    "input_radius",
    "output_radius",
    "ratio",
    "pitch_time",
    "load_sign",
    "load",
    "overload",
    "support",
    "delivery",
    "tracking",
    "reaction",
    "span_error",
    "center_span",
    "span_step",
    "center_depth",
    "center_axial",
    "axial_step",
    "completed",
    "ratio_error",
    "absolute_ratio_error",
    "phase_peak",
    "peak_reaction",
    "support_use",
    "closest",
    "work",
)
MOVE_FEATURES = (
    "radial",
    "radial_squared",
    "axial",
    "absolute_axial",
    "axial_squared",
    "clock_0",
    "clock_1",
    "clock_3",
)


@dataclass(frozen=True)
class Request:
    mesh: str
    span: float
    width: float
    axial: int
    step: int
    load: int
    pitch: int
    support: int
    goal: str
    radii: tuple[float, float]
    values: np.ndarray

    @property
    def poses(self):
        x, y, k = POSITIONS.T
        return np.stack(
            (self.span + x * self.width, self.axial + y * self.step, np.take((0, 1, 3), k)), 1
        )

    def moves(self, physical):
        x, y, k = POSITIONS.T
        if physical:
            span, dz, _ = self.poses.T
            radial = (sum(self.radii) - span) / 10.0
            axial = dz / 6.0
        else:
            radial = (2 - x) / 2.0
            axial = (y - 2) / 2.0
        return np.stack(
            (radial, radial**2, axial, np.abs(axial), axial**2, k == 0, k == 1, k == 2), 1
        ).astype(np.float32)


def parse(text):
    matched = PATTERN.fullmatch(text)
    if not matched:
        raise ValueError("Expected an exact placement request")
    (
        input_name,
        output_name,
        first,
        last,
        ra,
        rb,
        pitch,
        load,
        limit,
        goal,
        error,
        overload,
        trial,
        span,
        dx,
        axial,
        dz,
    ) = matched.groups()
    first, last, pitch, load, limit, overload, axial, dz = map(
        int, (first, last, pitch, load, limit, overload, axial, dz)
    )
    ra, rb, error, span, dx = map(float, (ra, rb, error, span, dx))
    if (
        first <= 0
        or last <= 0
        or first != int(input_name[1:])
        or last != int(output_name[1:])
        or goal not in REQUESTS
        or pitch not in (18, 54)
        or abs(load) not in (360, 810)
        or limit <= 0
        or overload * load <= 0
        or abs(overload) != {360: 810, 810: 1820}[abs(load)]
        or dz not in (1, 2)
        or not 0 < span < 200
        or error not in (0.15, 0.25)
        or not (0 < ra < 150 and 0 < rb < 150)
        or round(dx / error, 6) not in (2, 3, 4)
    ):
        raise ValueError("Invalid physical units or menu")
    if trial == "collision":
        obs = [0.0] * 8
    else:
        result = TRIAL.fullmatch(trial)
        if not result:
            raise ValueError("Unexpected trial field")
        ratio, phase, force, gap, work = map(float, result.groups())
        if not np.isfinite([ratio, phase, force, gap, work]).all() or min(phase, force, gap) < 0:
            raise ValueError("Invalid observed trial")
        obs = [
            1.0,
            (ratio - 1) / 0.05,
            abs(1 - ratio) / 0.05,
            phase / 0.3,
            force / 10,
            force / limit,
            gap / 0.68,
            work,
        ]
    vec = np.asarray(
        [
            *(part[0] == key for part in (input_name, output_name) for key in GEARS),
            first / 16,
            last / 16,
            ra / 50,
            rb / 50,
            first / last,
            pitch / 54,
            math.copysign(1, load),
            abs(load) / 810,
            abs(overload) / 1820,
            limit / 20,
            *(goal == g for g in REQUESTS),
            error / 0.25,
            (span + 2 * dx) / 100,
            dx,
            (ra + rb - span - 2 * dx) / 10,
            (axial + 2 * dz) / 6,
            dz / 2,
            *obs,
        ],
        dtype=np.float64,
    )
    if vec.shape != (len(REQUEST_FEATURES),) or not np.isfinite(vec).all():
        raise ValueError("Changed feature vector")
    # Bound the effect of a very large failed trial. Only printed values are used.
    return Request(
        input_name + "-" + output_name,
        span,
        dx,
        axial,
        dz,
        load,
        pitch,
        limit,
        goal,
        (ra, rb),
        np.clip(vec, -5, 5).astype(np.float32),
    )


def batch(prompts, physical):
    rows = [parse(text) for text in prompts]
    return np.stack([item.values for item in rows]), np.stack(
        [item.moves(physical) for item in rows]
    )
