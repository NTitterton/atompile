"""A second track turned over by a proper half-turn around the line of centers."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from nanollm.geometry import Atoms

from . import backdrive, beam, parts, tandem

SEPARATION = 76.0


def facing(rotor, phase, height):
    """Rotate one copy at its nominal engagement, flip around x, undo the nominal phase."""
    n = len(rotor.atoms)
    flipped = parts.rotate(rotor.atoms.xyz * [1, -1, -1], -2 * phase)
    second = flipped + [0, 0, SEPARATION - 2 * height]
    both = Atoms(np.tile(rotor.atoms.numbers, 2), np.vstack([rotor.atoms.xyz, second]))
    return parts.Rotor(
        rotor.key + ".opposed",
        rotor.teeth,
        both,
        np.vstack([rotor.bonds, rotor.bonds + n]),
        rotor.origin,
    )


def oriented(base, program, start=0.0):
    if (
        program.stagger is None
        or program.upper_axial is not None
        or program.trim
        or not np.isfinite(start)
    ):
        raise ValueError("Expected a symmetric pair of opposed tracks")
    # Stagger is the offset of the two contact patterns at zero phase, in pitches.
    lower = backdrive.oriented(base, replace(program, stagger=None), program.stagger / 2)
    a, b = lower.driver, lower.follower
    highest = max(a.atoms.xyz[:, 2].max(), b.atoms.xyz[:, 2].max() + program.axial)
    if SEPARATION - 2 * highest <= 3 * 3.4 * 1.05:
        raise ValueError("Insufficient gap between tracks")
    small = facing(a, 0, 0)
    large = facing(b, np.pi + 0.5 * b.period, program.axial)
    return parts.Mesh(
        beam.reorient(small, start * a.period), beam.reorient(large, -start * b.period)
    )


def setup(program, trial):
    shifted = program.move(trial.ds, trial.dz)
    mesh = oriented(backdrive.bodies(shifted), shifted, trial.start)
    if trial.input == "S16":
        return backdrive.exchange(mesh), tandem.Mount(shifted.span, -shifted.axial, 0)
    return mesh, tandem.Mount(shifted.span, shifted.axial, 0)


def run(program, trial, *, record=False):
    mesh, mount = setup(program, trial)
    duty = SimpleNamespace(
        load=trial.load, pitch=trial.pitch, support=trial.support, goal="delivery"
    )
    m = tandem.evaluate(
        mesh,
        mount,
        duty,
        dict(scale=trial.scale, cold=trial.cold),
        pitches=trial.pitches,
        dt=trial.dt,
    )
    if not record:
        return m
    if m["status"] == "unseated":
        return m, np.empty((0, 10))
    obs = tandem.run(
        mesh,
        mount,
        load_pn_nm=trial.load,
        pitch_ps=trial.pitch,
        pitches=trial.pitches,
        dt=trial.dt,
        scale=trial.scale,
        cold=trial.cold,
        phase=m["initial_phase_teeth"],
    )
    if any(m[k] != v for k, v in obs.metrics.items()):
        raise ValueError("Inconsistent trajectory")
    return m, obs.trace
