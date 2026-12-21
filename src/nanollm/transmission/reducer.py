"""Prospective 4:1 extrapolation using a fixed installation and a restricted cut menu."""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import carve, duty, dynamics, parts, retrofit, tandem, tournament
from nanollm.synthesis import questions, space

from . import coupled, radial

ROOT = Path("runs/four-to-one")
PLAN = Path("configs/four-to-one.json")
LOCK = "21587d18c403d09232cfdc636c77153ff1971375efb9374d2544796e0d01bcc2"
fingerprint = tournament.fingerprint


def read(path):
    return json.loads(path.read_bytes())


def save_once(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Cannot replace {path}")
    else:
        atomic_json(path, value)


def config():
    if digest(PLAN) != LOCK:
        raise ValueError("Wrong 4:1 protocol")
    return read(PLAN)


def menus(plan):
    return tuple(
        tuple(x)
        for x in [plan["driver_edits"], plan["follower_edits"], [4], [3], [plan["registration"]]]
    )


def programs(plan):
    return [list(p) for p in itertools.product(*menus(plan))]


@dataclass(frozen=True)
class Installation:
    pair: str
    load: int
    pitch: int
    span: float
    axial: float


def installations(plan):
    return [
        Installation(plan["pair"], *v)
        for v in itertools.product(
            plan["loads_pn_nm"],
            plan["pitch_times_ps"],
            plan["spans_angstrom"],
            plan["axials_angstrom"],
        )
    ]


def request(plan, w):
    return space.Request(w, plan["support_nn"], plan["goal"])


def prompt(plan, w, reading):
    text = questions.prompt(request(plan, w), reading)
    return (
        text
        + "\nOnly driver cuts 000, 057, 059, 060 and follower cuts 100, 150, 155, 157 are available. Keep the mount fixed at codes 204, 303, 400."
    )


@dataclass(frozen=True)
class OperatingPoint:
    """The 100 and 150 ps pitch periods lie outside the training speed range."""

    loads: tuple[int]
    pitch_ps: int
    dt_ps: float
    support_nn: int
    start: int
    span_delta: float
    axial_delta: float
    scale: float

    def __post_init__(self):
        if (
            len(self.loads) != 1
            or abs(self.loads[0]) not in (1080, 1620, 1296, 1944)
            or self.pitch_ps not in (80, 100, 120, 150)
            or self.dt_ps not in (0.01, 0.02)
            or self.support_nn != 8
            or self.start not in (0, 1, 3, 5, 7)
            or not abs(self.span_delta) <= 0.25
            or not abs(self.axial_delta) <= 0.9
            or not 0.99 <= self.scale <= 1.01
        ):
            raise ValueError("Invalid 4:1 operating conditions")


def conditions(plan, index, *, refine=False):
    grid = installations(plan)
    if not 0 <= index < len(grid) or refine and index % 8 not in plan["refine_slots"]:
        raise ValueError("Unknown 4:1 installation")
    request = grid[index]
    rng = np.random.default_rng([plan["seed"], index])
    common = dict(
        start=int(rng.integers(4)) * 2 + 1,
        span_delta=round(float(rng.uniform(-0.25, 0.25)), 6),
        axial_delta=round(float(rng.uniform(-0.9, 0.9)), 6),
        scale=round(float(rng.uniform(0.99, 1.01)), 6),
    )
    out = {}
    for label in plan["cases"]:
        load, pitch = request.load, request.pitch
        case = common
        if label == "nominal":
            case = dict(start=0, span_delta=0.0, axial_delta=0.0, scale=1.0)
        elif label == "overload":
            load, pitch = round(1.2 * load), round(0.8 * pitch)
        elif label == "reverse":
            load = -load
        out[label] = OperatingPoint(
            (load,), pitch, plan["dt_ps"] / (1 + refine), plan["support_nn"], **case
        )
    return out


@lru_cache(maxsize=1)
def shapes():
    plan = config()
    data = {}
    for rotor, codes in zip(plan["pair"].split("-"), menus(plan)[:2], strict=True):
        variants = retrofit.variants(rotor)
        for code in codes:
            v = variants[code]
            if v.part.teeth != int(rotor[1:]) or v.recipe != carve.PLAN[code]:
                raise ValueError("Changed periodic tooth edit")
            data[rotor, code] = v
    return data


def shape_metadata():
    out = {}
    for (name, code), v in shapes().items():
        part = v.part
        weights = np.where(part.atoms.numbers == 1, 1.008, 12.011)
        center = np.average(part.atoms.xyz[:, :2], weights=weights, axis=0)
        out[f"{name}/{code}"] = dict(
            source=part.origin,
            operations=list(v.recipe),
            atoms=len(weights),
            caps=len(v.caps),
            removed=len(v.removed),
            moment=part.inertia * dynamics.INERTIA_CONVERSION,
            mass=float(weights.sum()) * dynamics.INERTIA_CONVERSION,
            offset=float(np.linalg.norm(center)),
        )
    return out


def machine(w, program):
    driver, follower, x, z, k = program
    if w.pair != "S8-S32" or [x, z, k] != [4, 3, 0]:
        raise ValueError("Changed installation")
    bodies = shapes()
    mesh = parts.Mesh(bodies["S8", driver].part, bodies["S32", follower].part)
    return mesh, tandem.Mount(w.span, w.axial, k)


def sense(plan, w):
    mesh, mount = machine(w, space.CENTER)
    try:
        reading = dynamics.drive(
            mesh,
            mount.span,
            mount.axial,
            mount.clock,
            w.load,
            pitch_ps=w.pitch,
            dt=plan["dt_ps"],
            pitches=2,
            fast=True,
        ).metrics
    except ValueError as exc:
        if str(exc) not in duty.UNSEATED:
            raise
        reading = dict(status="unseated", reason=str(exc))
    return dict(request=request(plan, w).record(), reading=reading, prompt=prompt(plan, w, reading))


def provenance():
    src = Path(__file__).parents[2]
    code = [
        Path(m.__file__)
        for m in (carve, duty, dynamics, parts, retrofit, tandem, coupled, radial, questions, space)
    ]
    code += [
        Path(__file__),
        *[
            src / "nanollm" / f
            for f in (
                "gears/contact.c",
                "gears/trajectory.c",
                "transmission/coupled.c",
                "transmission/chain.c",
            )
        ],
    ]
    builds = [coupled.LIBRARY, parts.LIBRARY, parts.LIBRARY.with_name("_trajectory.so")]

    def signatures(paths):
        return {str(p.relative_to(src)): digest(p) for p in paths}

    return dict(reference=digest(parts.REFERENCE), code=signatures(code), build=signatures(builds))


def observations(root, workers):
    plan = config()
    records = dict(plan=LOCK, source=provenance(), parts=shape_metadata(), menu=programs(plan))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records["observations"] = list(pool.map(lambda w: sense(plan, w), installations(plan)))
    save_once(root / "observations.json", records)
    print(len(records["observations"]), "observations", fingerprint(records))


def check_observations(root, *, native=False):
    plan = config()
    data = read(root / "observations.json")
    if data["plan"] != LOCK or data["menu"] != programs(plan):
        raise ValueError("Wrong 4:1 measurements")
    if native and (data["source"] != provenance() or data["parts"] != shape_metadata()):
        raise ValueError("Wrong rotor or dynamics implementation")
    for w, obs in zip(installations(plan), data["observations"], strict=True):
        r = obs["reading"]
        if (
            obs["request"] != request(plan, w).record()
            or obs["prompt"] != prompt(plan, w, r)
            or (r["status"] == "unseated" and r["reason"] not in duty.UNSEATED)
            or (
                r["status"] != "unseated"
                and (
                    r["requested_pitches"] != 2
                    or r["load_pn_nm"] != w.load
                    or r["pitch_ps"] != w.pitch
                    or r["clock"]
                    or r["span_angstrom"] != w.span
                    or r["axial_angstrom"] != w.axial
                    or r["dt_ps"] != plan["dt_ps"]
                    or r["cold_start"]
                    or r["sigma_multiplier"] != 1
                )
            )
        ):
            raise ValueError("Changed 4:1 observation")
    return data


def simulate(plan, w, program, point, case, *, record=False):
    pair, mount = machine(w, program)
    return coupled.run(
        pair,
        mount,
        point,
        cold=case == "reverse",
        pitches=plan["pitches"],
        record=record,
        stiffness=plan["stiffness_n_m"],
        zeta=plan["damping_ratio"],
    )


def settings(point):
    return dict(asdict(point), loads=list(point.loads))
