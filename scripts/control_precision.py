"""Reproduce a sensitive contact by changing one order of floating point operations."""

import argparse
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import duty, dynamics
from nanollm.transmission import radial
from nanollm.transmission import torque_panel as motor


def first(mask):
    return int(np.argmax(mask)) if mask.any() else None


def compare(trace, target):
    fields = (
        "time",
        "driver",
        "follower",
        "velocity",
        "phase",
        "energy",
        "output_torque",
        "closest",
    )
    y = trace[:, [0, 1, 2, 3, 15, 8, 13, 14]]
    ref = target[:, [0, 1, 2, 3, 4, 5, 7, 8]]
    if len(ref) != len(y):
        raise ValueError("The trial ended at a different step")
    delta = np.abs(y - ref)
    data = {}
    for name, column in zip(fields, delta.T, strict=True):
        tick = first(column > 0)
        data[name] = dict(
            first=tick,
            at_first=float(column[tick]) if tick is not None else 0.0,
            maximum=float(column.max()),
        )
    crossings = {str(k): first(delta[:, 2] > k) for k in (1e-14, 1e-10, 1e-8, 1e-6, 1e-4)}
    return dict(fields=data, angle_thresholds_rad=crossings)


def measure():
    cfg = motor.read(motor.PLAN)
    case = next(c for c in motor.cases(cfg) if c["case"] == 8)
    pair, mount, identity = motor.systems(cfg)["original"]
    ask = motor.schedule(cfg, case, "regular")
    mesh, span, axial, clock = duty.prepare(pair, mount, ask)
    control = dynamics.drive(
        mesh,
        span,
        axial,
        clock,
        ask.loads[0],
        pitch_ps=ask.pitch_ps,
        dt=ask.dt_ps,
        pitches=cfg["pitches"],
        scale=ask.scale,
        fast=True,
    )
    source = Path(radial.__file__).with_suffix(".c")
    initial = source.read_text()
    old = "f=f*sw+e*grad;"
    variant = "f=f*sw+e*6.*a*(1.-a)/(.84*g->sigma[k]*r);"
    if initial.count(old) != 1:
        raise ValueError("Unknown support kernel")
    original = radial.LIBRARY
    outputs = {}
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        code = scratch / "variant.c"
        code.write_text(initial.replace(old, variant))
        other = scratch / "variant.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-O3",
                "-std=c11",
                "-fPIC",
                "-shared",
                "-I",
                str(source.parent),
                str(code),
                "-lm",
                "-o",
                str(other),
            ],
            check=True,
        )
        try:
            for label, lib in (("regrouped", other), ("aligned", original)):
                radial.integrator.cache_clear()
                radial.LIBRARY = lib
                data, trace = radial.run(
                    pair, mount, ask, stiffness=None, pitches=cfg["pitches"], record=True
                )
                summary = compare(trace, control.trace)
                outputs[label] = dict(
                    **summary,
                    ratio=data["ratio_fraction"],
                    peak_nn=data["peak_reaction_nn"],
                    delivery=data["delivery_fraction"],
                    relative_balance_error=data["energy_error_fraction"],
                    admissible=data["admissible"],
                )
        finally:
            radial.integrator.cache_clear()
            radial.LIBRARY = original
    result = control.metrics
    if not (
        math.isclose(result["ratio_fraction"], outputs["aligned"]["ratio"], abs_tol=1e-8)
        and all(r["maximum"] < 1e-7 for r in outputs["aligned"]["fields"].values())
    ):
        raise ValueError("Fixed-shaft check still differs")
    return dict(
        design=identity,
        installation=case,
        steps=len(control.trace) - 1,
        regular_dt_ps=ask.dt_ps,
        source_sha256=digest(source),
        ratio=result["ratio_fraction"],
        peak_nn=result["peak_reaction_nn"],
        clearance=result["min_r_over_sigma"],
        **outputs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("artifacts/contact-order.json"))
    args = parser.parse_args()
    result = measure()
    atomic_json(args.report, result)
    for mode in ("regrouped", "aligned"):
        print(mode, result[mode]["ratio"], result[mode]["fields"]["output_torque"])
