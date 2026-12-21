"""Compare two freely moving rotors with repeated direct evaluation of both bearings."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.bevel import contact, motor, shafts, study
from nanollm.bevel import dynamics as d

OUT = Path("reports/bevel-motor-check.json")


def independent(sim, body):
    design, q, m, t, _ = sim
    gears = body.drive, body.output
    a, b = body.meshing(design.mount, trim=False)
    ia, ib = gears[0].inertia * m.inertia, gears[1].inertia
    step = q.end / q.steps
    scale = q.load / d.TORQUE
    drag = abs(scale / q.omega)
    decay = math.exp(-step * drag / ib)

    def torques(x, y):
        mesh = contact.scan(a, b, [(x, y)])[0]

        def direct(side, theta, angle):
            return contact.scan(side.tube, side.gear, [(0.0, theta - angle * math.tau)])[0, 5]

        return mesh[4] + direct(gears[0], x, design.input_tube), mesh[5] + direct(
            gears[1], y, design.output_tube
        )

    x = q.start * d.PITCH
    y = x + design.phase * d.PITCH
    u = v = 0.0 if q.cold else q.omega
    tx, ty = torques(x, y)
    load = motor_work = estimated_work = 0.0
    errors = []
    each = max(1, round(m.interval_ps / step))
    for i, row in enumerate(t[1:]):
        if i % each == 0:
            target = min(1.0, i * step / q.pitch_ps) if q.cold else 1.0
            command = scale * min(m.limit, max(0.0, m.bias + m.gain * (target - u / q.omega)))
        ux = u + step * (tx + command) / (2 * ia)
        vy = v + step * ty / (2 * ib)
        load += 0.5 * ib * vy**2 * (1.0 - decay**2)
        motor_work += command * ux * step
        estimated_work += t[i, 25] * (row[1] - t[i, 1])
        x += ux * step
        y += vy * step * (1.0 + decay) / 2
        tx, ty = torques(x, y)
        u = ux + step * (tx + command) / (2 * ia)
        v = vy * decay + step * ty / (2 * ib)
        errors.append(
            [
                x - row[1],
                y - row[2],
                u - row[24],
                v - row[3],
                load - row[4],
                motor_work - estimated_work,
                command - t[i, 25],
            ]
        )
    return np.max(np.abs(errors), axis=0)


def evaluate():
    table = shafts.load()
    body = d.assembly()
    mount = d.Mount(1.375, 1.375, -0.10)
    paths = []
    for cold, sign, extra in ((False, -1, 1), (True, 1, 8), (False, 1, 2), (True, -1, 1)):
        gear = d.Design(mount, 0.005, 7 / 32, 1 / 24)
        q = d.Run(36, sign * 810, cold, 0.005, 1, -0.025)
        m = motor.Motor(1.1, 5, 2, extra, 0.05)
        sim = motor.solve(gear, q, table, m)
        r = motor.summarize(sim)
        t = sim.trace[:101]
        if len(t) != 101:
            raise ValueError("Unexpected collision")
        gap = independent(sim._replace(trace=t), body)
        if not np.isfinite(gap).all() or gap.max() > 2e-6 or gap[:2].max() > 1e-8:
            raise ValueError("Check the independent motion or motor control")
        fields = ("angle_a", "angle_b", "speed_a", "speed_b", "load_ev", "motor_ev", "torque_ev")
        paths.append(
            dict(
                motor=asdict(m),
                trial=asdict(q),
                steps=len(t) - 1,
                max_error=dict(zip(fields, gap.tolist(), strict=True)),
                balance=r["relative_error"],
            )
        )
    return dict(
        paths=paths,
        protocol=study.PIN,
        checks=digest(Path(__file__)),
        bounded=digest(motor.SOURCE),
        simulation=digest(Path(motor.__file__)),
        mesh=digest(contact.SOURCE),
        support=shafts.PIN,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    observed = evaluate()
    if not args.verify and not OUT.exists():
        atomic_json(OUT, observed)
    expected = json.loads(OUT.read_bytes())
    for a, b in zip(observed.pop("paths"), expected.pop("paths"), strict=True):
        x, y = a.pop("max_error"), b.pop("max_error")
        np.testing.assert_allclose(a.pop("balance"), b.pop("balance"), atol=2e-8, rtol=0)
        if a != b or x.keys() != y.keys():
            raise ValueError("Different controls or fields")
        print(
            a["trial"]["load"],
            a["trial"]["cold"],
            "maximum angle error",
            max(x["angle_a"], x["angle_b"]),
        )
        np.testing.assert_allclose(list(x.values()), [y[key] for key in x], atol=5e-10, rtol=0)
    if observed != expected:
        raise ValueError("Different numerical implementation")
    print(OUT, digest(OUT))
