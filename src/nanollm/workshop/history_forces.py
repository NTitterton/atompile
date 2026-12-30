"""Recover all path forces from the two endpoints, seven knots and the original engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from atompile.fetch import digest

from . import history_rows as g

st, sc = g.st, g.st.sc


def setup(engine, library):
    plan = g.p.report("shape-change-plan")
    if (
        plan["runner"] != digest(Path(engine.__file__))
        or digest(library) != plan["library"]
        or plan["sources"]["nanollm.gears.stationary"]
        != digest(Path(engine.rig.stationary.__file__))
    ):
        raise ValueError("Need the original scalar sampler and library")
    return engine.rig.Simulator.local()


def body(drawing):
    z, x = st.gear_states.numbers_and_positions(drawing)
    return SimpleNamespace(
        atoms=SimpleNamespace(numbers=z, xyz=x), bonds=np.asarray(drawing["bond_index"])
    )


def knots(root, item, rows):
    n = json.loads(item["header_json"])["sites"]
    folder = Path("shape-change") / "measure" / item["history"]
    return [
        g.values(root, folder / f"knot-{i}.bin", n, rows[sc.SUBDIVISIONS * i])[:, :3]
        for i in range(1, sc.INTERVALS)
    ]


def recover(sampler, sim, library, rotor, line, item, phase, rows, interior):
    """Rerun even the constrained knots. A single changed force byte invalidates the build."""
    if (
        phase not in sc.PATHS
        or (phase == "straight") != (interior is None)
        or len(rows) != sc.COUNT + 1
    ):
        raise ValueError("Wrong sample sequence")
    for i, record in enumerate(rows):
        y = sc.position(line.a, line.b, interior, i)
        check, raw, _ = sampler.sample(sim, library, rotor, line, i, y)
        if check != record:
            raise ValueError("Path sample failed to reproduce")
        data = st.gear_states.array(len(y), raw, record["state_sha256"])
        yield g.point(item, phase, i, item["sector"], 0, record, data)


def generate(engine, sim, library, root, rotor, item, line, path):
    if path.get("failure") is not None:
        return
    part = body(rotor)
    samples = path["curves"]
    interior = knots(root, item, samples["bent"])
    for name in sc.PATHS:
        route = interior if name == "bent" else None
        yield name, recover(engine, sim, library, part, line, item, name, samples[name], route)
