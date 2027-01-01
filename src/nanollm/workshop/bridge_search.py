"""Reconstruct caps and geometry at proposal time. Do not solve the changed network."""

from __future__ import annotations

from atompile import bridge_search as plans

from . import two_bridges as build


def inspect(level, index, paths):
    if type(index) is not int or not 0 <= index < plans.b.SIZES[level]:
        raise ValueError("Invalid index")
    try:
        wheel, sites = build.drawing(level, paths)
    except build.model.p.c.Rejected as exc:
        if str(exc) not in plans.b.rf.REJECTED:
            raise
        return {"status": str(exc)}
    return dict(
        status="eligible",
        carbon_sha256=build.model.cut.edge.stamp(sites),
        caps=len(wheel.caps),
        drift_A=wheel.checks["center_change_angstrom"],
    )
