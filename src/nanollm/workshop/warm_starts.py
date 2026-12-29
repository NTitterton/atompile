"""Restore starting states, analytic controls and independent heat streams."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from atompile import gear_states
from atompile.fetch import digest
from nanollm.gears import stationary
from nanollm.geometry import Atoms
from nanollm.lammps import POTENTIAL_SHA256

from . import body_cuts, regrow
from . import warm_rim as dynamics

CONFIG = Path("configs/warm-rim.json")
PIN = "186b74a3b1fe8c1064122fe58f314ee0de276155ac511e6204ed8af8dd9de7e4"
VERSION = 20250722


def settings():
    if digest(CONFIG) != PIN:
        raise ValueError("Different heat test")
    return json.loads(CONFIG.read_bytes())


def dependencies(cfg):
    out = {}
    for key, sha in cfg["reports"].items():
        src = Path("reports") / (key + ".json")
        if digest(src) != sha:
            raise ValueError("Changed static measurements")
        out[key] = json.loads(src.read_bytes())
    return out


def controls(series, fixture, cfg):
    """Compare against one ideal torsional spring with only the assigned rim mass."""
    if [r["load_pN_nm"] for r in series] != [0, 1000, 0, -1000, 0, 1000, 0, -1000, 0]:
        raise ValueError("Changed static loads")
    delta = [
        (r["angle_mdeg"] - series[0]["angle_mdeg"]) * math.copysign(1, r["load_pN_nm"])
        for r in series[1::2]
    ]
    if not all(math.isfinite(y) and y > 0 for y in delta):
        raise ValueError("Static rim turned the wrong way")
    static = math.fsum(delta) / len(delta)
    angle = math.radians(static / 1000)
    stiff = 1000 / (dynamics.EV_TO_PN_NM * angle)
    freq = math.sqrt(stiff / fixture.inertia)
    sigma = math.sqrt(dynamics.KB * cfg["kelvin"] / stiff)
    times = range(cfg["sample_fs"], cfg["hold_fs"] + 1, cfg["sample_fs"])
    response = [
        static * (1 - math.cos(freq * t * 0.001)) for t in times if t > cfg["read_after_fs"]
    ]
    return dict(
        static_mdeg=static,
        stiffness_eV_rad2=stiff,
        equilibrium_sigma_mdeg=math.degrees(sigma) * 1000,
        elastic_energy_over_kBT=0.5 * (angle / sigma) ** 2,
        period_ps=2 * math.pi / freq,
        cold_window_mdeg=math.fsum(response) / len(response),
    )


@dataclass
class Gear:
    part: object
    fixture: dynamics.Fixture
    zero: np.ndarray
    meta: dict

    def engine(self, sim, library):
        z = self.part.atoms.numbers
        half = len(z) // 2
        pair = (Atoms(z[:half], self.fixture.x0[:half]), Atoms(z[half:], self.fixture.x0[half:]))
        return stationary.forces(sim, pair, path=library)


def recover(cfg, idx, root):
    item = cfg["fixtures"][idx]
    name = item["name"]
    key = item["body"]
    data = dependencies(cfg)
    left, stock = body_cuts.stock()
    if name == "stock":
        part = stock.base
        rows = data["compliance"]["readings"][key]
        origin = Path("compliance-points") / (key + ".0.bin")
    elif name == "lighter":
        first = data["lighter-response"]["drawings"][key]
        ((seed, arm, floor),) = first["entries"]
        pick = data["lighter-gears"]["selection"][str(seed)][arm]["choices"][str(floor)]
        ids = pick["removed_carbon_ids"]
        if body_cuts.stamp(ids) != first["carbon_sha256"]:
            raise ValueError("Different lighter drawing")
        part = stock.build(np.asarray(ids)).part
        rows = data["lighter-response"]["readings"][key]
        origin = Path("nominee-points") / key / (first["source"] + ".0.bin")
    elif name == "reinforced":
        part = regrow.restore(data["reinforce"]["finalists"][key]["body"])
        rows = data["reinforce-loads"]["trials"][key]["readings"]
        origin = Path("reinforced-states") / key / "updated-240317.0.bin"
    else:
        raise ValueError("Unknown follower")
    n = len(part.atoms)
    if (
        body_cuts.mass(left.atoms) + body_cuts.mass(part.atoms) != item["pair_mDa"]
        or n != item["atoms"]
        or item["zero"] != rows[0]["state_sha256"]
    ):
        raise ValueError("Incorrect drawing")
    raw = root / origin
    if (
        not raw.is_file()
        or raw.is_symlink()
        or raw.stat().st_size != 48 * n
        or not raw.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Missing or unsafe initial state")
    yf = gear_states.array(n, raw.read_bytes(), item["zero"])
    z, x = part.atoms.numbers, part.atoms.xyz
    check = gear_states.compare(dict(atomic_numbers=z, positions_angstrom=x), rows[0], yf)
    fixture = dynamics.Fixture(z, x, yf[:, :3])
    metadata = dict(
        **item,
        file=origin.as_posix(),
        constraints=check,
        potential_eV=rows[0]["energy_eV"],
        inertia_eV_ps2=fixture.inertia,
        dof=len(fixture.mass),
        ideal=controls(rows, fixture, cfg),
    )
    return Gear(part, fixture, yf, metadata)


def jobs(cfg):
    """Spread the more expensive timestep checks across the schedule."""
    result = []
    for label, seeds in [("main", cfg["seeds"]), ("rest", [0]), ("fine", [0, cfg["seeds"][0]])]:
        for seed in seeds:
            for i, f in enumerate(cfg["fixtures"]):
                h = cfg["check_step_fs"] if label == "fine" else cfg["step_fs"]
                warm = dynamics.count(cfg["heating_fs"], h) if seed else 0
                steps = warm + len(cfg["loads_pN_nm"]) * dynamics.count(cfg["hold_fs"], h)
                name = f["name"]
                result.append(
                    dict(
                        id=f"{name}-{label}-{seed}",
                        gear=name,
                        stream=i,
                        seed=seed,
                        step_fs=h,
                        steps=steps,
                    )
                )
    return result


def prepare(cfg, root, sim, library, probe):
    inventory = []
    for i in range(len(cfg["fixtures"])):
        gear = recover(cfg, i, root)
        with gear.engine(sim, library) as engine:
            if engine.version != VERSION:
                raise ValueError("Wrong engine")
            y = gear.fixture.x0
            energy, f = engine.compute(y)
            mask = np.zeros(len(f), dtype=bool)
            mask[gear.fixture.rim] = True
            wide, narrow, fd = probe(engine.compute, y, mask)
        de = abs(energy - gear.meta["potential_eV"])
        df = float(np.max(np.abs(f - gear.zero[:, 3:])))
        dt = abs(fd - gear.meta["constraints"]["holding_pN_nm"])
        if max(de, df) > 2e-6 or dt > 0.1:
            raise ValueError("Initial force or torque failed")
        inventory.append(
            dict(
                **gear.meta,
                energy_error_eV=de,
                force_error_eV_A=df,
                holding_fd_pN_nm=[wide, narrow, fd],
                torque_error_pN_nm=dt,
            )
        )
    schedule = jobs(cfg)
    return dict(
        version="warm-plan-1",
        config=PIN,
        engine=VERSION,
        potential=POTENTIAL_SHA256,
        library=digest(library),
        numpy=np.__version__,
        sources={
            p.as_posix(): digest(p)
            for p in (
                Path("src/nanollm/workshop/warm_starts.py"),
                Path("src/nanollm/workshop/warm_rim.py"),
                Path("src/nanollm/workshop/warm_steps.py"),
                Path("scripts/workshop/warm_rim.py"),
                Path("src/nanollm/gears/stationary.py"),
                Path("src/nanollm/lammps.py"),
                Path("src/atompile/gear_states.py"),
                Path("scripts/workshop/check_compliance.py"),
            )
        },
        fixtures=inventory,
        cases=schedule,
        first_steps=sum(row["steps"] for row in schedule),
        sample_interval_fs=cfg["sample_fs"],
        columns=[
            "angle_rad",
            "rate_rad_ps",
            "potential_eV",
            "kinetic_eV",
            "rim_internal_eV_rad",
            "heat_eV",
            "work_eV",
            "energy_residual_eV",
            "peak_residual_eV",
            "max_shift_A",
        ],
        angles="relative to relaxed zero-torque rim, counterclockwise viewed from +z",
        states="finished atom order, little-endian float64, positions (A), velocities (A/ps), internal forces (eV/A), three components each",
    )
