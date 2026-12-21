"""Propose, test, revise and export a machine without executing generated code."""

from __future__ import annotations

import json

from atompile.fetch import atomic_json, digest
from nanollm.gears.dynamics import initialize
from nanollm.gears.parts import Mesh
from nanollm.geometry import Bearing
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.posttrain.arena import BearingBrief, GearBrief, measured
from nanollm.posttrain.moving_arena import MovingBrief

from .env import Episode


def as_example(task, data):
    if task == "gear":
        b = GearBrief(**data)
        return b.example(measured(b.mesh))
    if task == "drive":
        return MovingBrief(**data).example()
    if task == "bearing":
        return BearingBrief(**data).example()
    raise ValueError("Unknown machine")


def solve(example, budget, *, language=None, editor=None, opening=None):
    if opening is not None and language is not None:
        raise ValueError("Only one initial proposer")
    if language is None and editor is None and (opening is None or budget != 1):
        raise ValueError("Supply a model, an editor or one manual proposal")
    game = Episode.from_example(example, budget)
    request = game.state.request
    predictions = None
    if language is not None:
        predictions = language.predict(request.prompt, request.actions, keep=budget)
        opening = predictions["moves"][0]
    if opening is not None:
        game.step(opening)
    while not game.state.done:
        if editor is not None:
            move = editor.propose(game.state)
        else:
            move = predictions["moves"][len(game.state.history)]
        game.step(move)
    return game.state, predictions


def coordinates(request, code, path):
    """Export only seated gear placements. State the fixed-axis assumptions in the report."""
    physical = request.physical(code)
    if request.task == "bearing":
        bearing = Bearing.parse(physical["bearing"])
        bearing.write_xyz(path)
        return dict(
            pose="coaxial",
            gap_angstrom=bearing.gap,
            first_atoms=bearing.shaft.size,
            second_atoms=bearing.sleeve.size,
            sha256=digest(path),
        )
    mesh = Mesh.parse(physical["mesh"])
    span = physical["span_angstrom"]
    axial = physical["axial_angstrom"]
    clock = physical["clock"]
    phase = initialize(mesh, span, axial, clock, physical["load_pn_nm"] / EV_TO_PN_NM, 1.0)
    pose = mesh.poses(0, clock + phase, span, axial)
    a, b = mesh.place(pose)
    with path.open("w") as f:
        print(len(a) + len(b), file=f)
        print(
            f"{mesh.key} {code} angstrom, first {len(a)} atoms driver, remainder follower", file=f
        )
        for atoms in (a, b):
            for number, (x, y, z) in zip(atoms.numbers, atoms.xyz, strict=True):
                element = {1: "H", 6: "C"}[int(number)]
                print(f"{element} {x:.9f} {y:.9f} {z:.9f}", file=f)
    return dict(
        pose="loaded equilibrium, fixed parallel axes",
        first_atoms=len(a),
        second_atoms=len(b),
        driver_rad=float(pose[0]),
        follower_rad=float(pose[1]),
        phase_teeth=phase,
        sha256=digest(path),
    )


def save_result(output, state, example, predictions, provenance, *, xyz=True):
    record = state.record()
    record.update(
        id=example.id,
        split=example.split,
        group=example.group,
        request=json.loads(example.details),
        language=predictions,
        controllers=provenance,
        all_conditions_pass=state.best[1].admissible,
    )
    output.mkdir(exist_ok=False, parents=True)
    if xyz:
        try:
            record["structure"] = coordinates(state.request, state.best[0], output / "design.xyz")
        except ValueError as err:
            if str(err) not in {
                "No initial collision-free mesh",
                "Initial load is outside the engagement",
                "Unresolved initial load",
            }:
                raise
            record["structure"] = dict(unavailable=str(err))
    atomic_json(output / "design.json", record)
    return record
