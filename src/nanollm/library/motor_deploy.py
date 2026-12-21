"""Screen a whole program and measure it on the same motor used for training."""

from __future__ import annotations

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.gears import duty, panel
from nanollm.transmission import coupled

from .motor_score import grade


def screen(domain, req, program):
    mesh, mount = domain.build(req.window, program)
    setting = duty.Duty((req.load,), req.pitch, dt_ps=0.02, support_nn=req.support)
    trial, _ = coupled.run(mesh, mount, setting, stiffness=100.0, zeta=0.3, pitches=4)
    score = grade(trial, req)
    if score["admissible"] != trial["admissible"] or score["credit"] != trial["credit"]:
        raise ValueError("Motor screening and physical measurements disagree")
    return dict(trial, **score)


def qualify(folder):
    """Keep the prescribed motion for direct comparison and preserve its original file hashes."""
    control, mesh, mount, brief = panel.open_pair(folder)
    cfg = control["operation"]
    setting = duty.Duty(
        (brief.load,), brief.pitch, dt_ps=cfg["max_dt_ps"], support_nn=brief.support
    )
    result, trace = coupled.run(
        mesh, mount, setting, pitches=cfg["pitches"], stiffness=100.0, zeta=0.3, record=True
    )
    # Both simulations start under the same load at the same registered position.
    if result.get("initial_phase_teeth") != control["simulation"].get("initial_phase_teeth"):
        raise ValueError("Motor and speed control must start from the same pose")
    result["pair_sha256"] = digest(folder / "pair.json")
    if trace is not None:
        if (
            trace.shape != (result["steps"] + 1, len(coupled.COLUMNS))
            or not np.isfinite(trace).all()
        ):
            raise ValueError("Invalid motor trajectory")
        np.savez_compressed(folder / "motor.npz", trace=trace, columns=np.array(coupled.COLUMNS))
        result["trace_sha256"] = digest(folder / "motor.npz")
    atomic_json(folder / "motor.json", result)
    return result
