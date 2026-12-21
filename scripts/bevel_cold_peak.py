"""Resolve the single near-threshold cold failure with smaller time steps."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import bevel_peaks as peaks
import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import contact, dynamics, geometry, service, shafts

OUTPUT = Path("reports/bevel-cold-peak.json")


def run():
    cfg, base = peaks.settings()
    name, record = list(peaks.agenda(cfg, base))[-1]
    if name != "cold" or record["violations"] != ["mesh"]:
        raise ValueError("Unexpected cold launch")
    d = peaks.design(base, record["case"], record["index"])
    trial = dynamics.Run(**record["trial"])
    rows = []
    support = shafts.load()
    for depth in range(3):
        probe = replace(trial, dt=trial.dt / 2**depth)
        run = dynamics.solve(d, probe, support)
        row = service.grade(dynamics.summarize(run), base["gates"])
        if depth == 0 and not peaks.play.same(
            dict(index=record["index"], case=record["case"], **row), record
        ):
            raise ValueError("Different cold launch")
        i = int(np.argmax(np.linalg.norm(run.trace[:, 9:12], axis=1)))
        t, a, b = run.trace[i, :3]
        direct = contact.oracle(geometry.assembly(), d.mount, a, b)
        np.testing.assert_allclose(direct[1:4], run.trace[i, 9:12], atol=1.0e-7, rtol=1.0e-7)
        rows.append(
            dict(
                trial=asdict(probe),
                summary=row,
                step=i,
                ps=float(t),
                alpha=float(a),
                beta=float(b),
                force_nn=(direct[1:4] * dynamics.NN).tolist(),
            )
        )
        print(probe.dt * 1000, t, row["peak_nn"]["mesh"], row["violations"], flush=True)
    return dict(
        analysis=digest(Path(__file__)),
        protocol=peaks.PIN,
        source=peaks.key(name, record),
        rows=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    data = run()
    if not a.verify and not OUTPUT.exists():
        atomic_json(OUTPUT, data)
    if not peaks.play.same(data, peaks.play.sim.read(OUTPUT)):
        raise ValueError("The recorded resolution check differs")
    print(OUTPUT, digest(OUTPUT))
