"""Measure only publicly nominated or sampled simultaneous edits."""

from __future__ import annotations

import numpy as np

from atompile import bridge_screen as score

from . import two_bridges as build


def solve(f, job, reverse):
    features, old, _, body, _, _ = build.bank()
    if score.b.stamp(f) != score.b.stamp(features):
        raise ValueError("Wrong reference")
    wheel, sites = build.drawing(job["level"], job["paths"])
    if (
        build.model.cut.edge.stamp(sites) != job["carbon_sha256"]
        or len(wheel.caps) != job["caps"]
        or wheel.checks["center_change_angstrom"] != job["drift_A"]
    ):
        raise ValueError("Different drawing")
    if reverse:
        # Re-derive the final vacancy set with both restores before all six removals.
        key = score.b.ids(f, job["level"], job["paths"])
        changed = score.b.edit(f, old, key[::-1])
        graph = build.carbon(body, changed)
        if sites != changed or not np.array_equal(
            wheel.part.atoms.xyz[wheel.part.atoms.numbers == 6],
            graph.atoms.xyz,
        ):
            raise ValueError("Different carbon graph")
        part = graph
    else:
        part = wheel.part
    return score.record(f, job, build.model.original.stiffness(part))
