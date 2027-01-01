"""Reseat the split wheel or its parent after moving the shafts, preserving the original clock."""

from __future__ import annotations

from atompile import mount_window as window

from . import finer_mount as earlier


def run(shapes, start, source):
    mesh, _ = earlier.geometry(shapes, start)
    release = earlier.solver.equilibrium(mesh, source)
    angle = earlier.solver.inspect(release)[0]
    if angle is None:
        return release, None
    effective = dict(source, initial_phase_teeth=angle)
    state, tape = earlier.motion(mesh, effective)
    return release, earlier.pack(state, tape, effective)


def control(shapes, start):
    src = window.prior.source(start, start["step"])
    return run(shapes, start, src)


def measure(shapes, start, case):
    src = window.setup(start, case)
    release, raw = run(shapes, start, src)
    record = dict(source_id=start["id"], settings=src, release=release, raw=raw)
    window.decode(start, case, record)
    return record
