"""Pose settled gears on the original hubs. Keep the original displacement metric."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atompile import contact_preparation as study

from . import peak_contacts as sim


@dataclass(frozen=True)
class Prepared(sim.Fixed):
    """Use the earlier hub set and solver geometry, with mobile displacements from B."""

    start: np.ndarray

    def positions(self, q):
        if (
            q.shape != self.zeros().shape
            or q[-1] != 0.0
            or not np.isfinite(q).all()
            or self.start.shape != (len(self.hub), 3)
        ):
            raise ValueError("Expected the same sites and fixed shaft angles")
        xyz = self.start.copy()
        xyz[~self.hub] += q[:-1].reshape(-1, 3)
        return xyz


def setup(shapes, points, row):
    frame = study.held.place(shapes, row)
    xyz = study.bend.pose(points, row)
    contact = study.interface(frame, xyz)
    body = Prepared(frame.driver, frame.follower, frame.axis, xyz)
    return body, contact


def read(engine, library, body):
    xyz = body.positions(body.zeros())
    with sim.engine.forces(engine, sim.pair.pieces(body, xyz), path=library) as calc:
        if calc.version != sim.pair.VERSION:
            raise ValueError("Different release of LAMMPS")
        e, f = calc.compute(xyz)
    return dict(
        energy_eV=float(e),
        state=sim.state_digest(sim.pair.encode(xyz, f)),
        start=study.force.evaluate(body, xyz, f),
    )


def initial(cfg, row, shapes, points, reference, engine, library, source):
    frame, contact = setup(shapes, points, row)
    if engine is not None:
        reading = None if study.exclusions(contact) else read(engine, library, frame)
    else:
        reading = source["reading"]
    internal = reference["measured"][row["drawing"]][str(study.bend.SPANS[0])]["internal_eV"]
    result = study.measurement(cfg, row, contact, internal, reading)
    if source is not None and result != source:
        raise ValueError("Changed prepared contact or readings")
    return result


def minimize(engine, library, frame):
    try:
        result, raw = sim.simulate(engine, library, frame)
    except ValueError as exc:
        if str(exc) not in sim.pair.FAILURES:
            raise
        result, raw = dict(stop=str(exc), state=None), None
    result["flags"] = study.score.grade(result)
    sim.recover(frame, result, raw)
    return result, raw


def comparison(row, prepared, last, frame, raw, old):
    flags = study.endpoint(row, prepared, last)
    if last is not None:
        sim.recover(frame, last, raw)
    elif raw is not None:
        raise ValueError("Unexpected final state for excluded pose")
    delta = None
    if not flags:
        if old is None or old.stage != "relaxed" or old.row != row:
            raise ValueError("Unmatched original endpoint")
        new = np.frombuffer(raw, dtype="<f8").reshape(-1, 6)
        if not np.allclose(old.values[frame.hub, :3], new[frame.hub, :3], rtol=0, atol=3e-11):
            raise ValueError("Moved reference site")
        delta = study.differences(
            old.values[:, :3],
            new[:, :3],
            row["held_nN"],
            study.score.support(last["final"]),
            old.energy_eV,
            last["energy_eV"],
        )
    return dict(
        **study.label(row), previous=row["relaxed_sha256"], answer=last, flags=flags, delta=delta
    )
