"""Recover the committed carbon sets and prove that all thirteen share a rim."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from atompile import trim_service as score

from . import body_archive as arc
from . import edge_trimming as edge
from . import five_loads as f


def candidates():
    parent = json.loads(edge.s.PLAN.read_bytes())
    actions = arc.compressed(edge.HISTORY, edge.LIMIT)
    return score.inventory(parent, actions)


def assemble(rows, settings, exterior):
    pair = f.fleet()["reference"].machine
    driver, body = f.c.stock()
    reference = f.describe(f.Rig("reference", pair))
    front = exterior(pair.follower)
    clearance = settings["span_A"] - driver.radius - 32.0
    if clearance <= 3 * 3.4 or len(front) != 4768 or reference["mass_mDa"] != score.e.STOCK:
        raise ValueError("Changed control or contact condition")
    meshes = {}
    drawings = {}
    for name in score.NAMES:
        row = rows[name]
        cut = body.build(row["removed"])
        mesh = f.parts.Mesh(driver, cut.part)
        desc = f.describe(f.Rig(name, mesh))
        if (
            desc["mass_mDa"] != row["mass_mDa"]
            or len(cut.caps) != row["caps"]
            or score.e.stamp(row["removed"]) != row["carbon_sha256"]
            or not np.array_equal(exterior(cut.part), front)
            or any(
                desc[k] != reference[k]
                for k in ("driver", "driver_atoms", "envelope_A", "diameters_A")
            )
        ):
            raise ValueError("Changed gear, caps or envelope")
        drawings[name] = dict(
            **desc,
            carbon_sha256=row["carbon_sha256"],
            caps=row["caps"],
            removed=row["removed"],
            center_change_A=cut.checks["center_change_angstrom"],
        )
        meshes[name] = mesh
    if len({x["follower"] for x in drawings.values()}) != len(score.NAMES):
        raise ValueError("Duplicate geometry")
    outside = dict(
        radius_A=32.0,
        atoms=len(front),
        sha256=hashlib.sha256(front.tobytes()).hexdigest(),
        minimum_clearance_A=clearance,
    )
    return drawings, meshes, outside
