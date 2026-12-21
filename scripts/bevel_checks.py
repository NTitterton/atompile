"""Check the geometry, contact kernel, support interpolation and integration separately."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from atompile.fetch import atomic_json, digest
from nanollm import reference
from nanollm.bevel import contact as c
from nanollm.bevel import dynamics as d
from nanollm.bevel import geometry as g
from nanollm.bevel import shafts
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN as NN
from nanollm.mechanics import EV_TO_PN_NM as TORQUE

REPORT = Path("reports/bevel-checks.json")


def receipt():
    files = [Path(__file__), c.SOURCE, *(Path(k.__file__) for k in [g, c, d, shafts, reference])]
    return dict(
        revision=reference.REVISION,
        assembly=g.RAW,
        source={k.name: digest(k) for k in files},
        compiler=list(c.OPTIONS),
        support=shafts.PIN,
    )


def peak(x):
    return float(np.max(np.abs(x)))


def supports(pair):
    n = d.NODES
    body = g.assembly()
    theta = (np.arange(n) + 0.5) * 2 * np.pi / n
    result = {}
    for name in ("drive", "output"):
        piece = getattr(body, name)
        source = getattr(pair, name)
        direct = c.scan(piece.tube, piece.gear, np.column_stack([theta * 0, theta]))
        approx = d.sampling(source, theta)
        difference = direct - approx
        values = np.vstack([source, direct])
        out = dict(
            nodes=n,
            off_grid=n,
            minimum_ratio=float(values[:, 7].min()),
            lower_bound=d.lower_ratio(piece, source),
            peak_torque_pn_nm=peak(values[:, 5]) * TORQUE,
            potential_range_ev=float(np.ptp(values[:, 0])),
            force_nn=float(np.linalg.norm(values[:, 1:4], axis=1).max() * NN),
            max_energy_error_ev=peak(difference[:, 0]),
            max_torque_error_pn_nm=peak(difference[:, 5]) * TORQUE,
            max_force_error_nn=float(np.linalg.norm(difference[:, 1:4], axis=1).max() * NN),
        )
        result[name] = out
        print(name, out, flush=True)
        if (
            out["lower_bound"] < 0.68
            or out["lower_bound"] > out["minimum_ratio"]
            or out["max_energy_error_ev"] > 1e-5
            or out["max_torque_error_pn_nm"] > 1
            or out["max_force_error_nn"] > 0.02
        ):
            raise ValueError("Excessive support interpolation error")
    return result


def poses():
    for i in range(40):
        a = (i * 2.399963229728653) % (2 * np.pi)
        b = a + 0.022 * np.sin(i * 3.2)
        yield (
            g.Mount(
                1.2 + 0.2 * np.cos(i).item(), 1.4 - 0.15 * np.sin(i).item(), 0.15 * (i % 7 - 3)
            ),
            a,
            b,
        )


def fields(body):
    mesh = []
    support = []
    derivatives = []
    h = 1.0e-6
    # Poses depend only on index. Do not filter by clearance or fitted play.
    for mount, a, b in poses():
        t = [(a, b), (a - h, b), (a + h, b), (a, b - h), (a, b + h)]
        result = c.scan(*body.meshing(mount), t)
        ref = c.oracle(body, mount, a, b)
        mesh.append(peak(result[0] - ref))
        diff = result[2::2, 0] - result[1::2, 0]
        derivatives.append(peak(result[0, 4:6] + diff / (2 * h)))
        for name, angle in [("drive", a), ("output", b)]:
            p = getattr(body, name)
            exact = c.oracle(body, mount, a, b, name)
            direct = c.scan(p.tube, p.gear, [(0.0, angle)])[0]
            support.append(peak(direct - exact))
    item = dict(
        gear_poses=len(mesh),
        shaft_poses=len(support),
        derivatives=2 * len(derivatives),
        max_mesh_error=max(mesh),
        max_shaft_error=max(support),
        step_radian=h,
        max_derivative_error_ev=max(derivatives),
    )
    print("point checks", item, flush=True)
    if max(mesh + support) > 1e-8 or max(derivatives) > 1.0e-4:
        raise ValueError("Wrong forces, torques or gaps")
    return item


def coverage(body):
    # Evaluate all four pieces at the CAD pose and check the diameter of each omitted interface.
    p = body.pose(g.Mount(), 0.0, 0.0)
    groups = [p[body.chunks == k] for k in range(4)]
    dmin = {}
    for i in range(4):
        for j in range(i + 1, 4):
            gap = float(cKDTree(groups[i]).query(groups[j], workers=1)[0].min())
            dmin[f"{i}-{j}"] = gap
    if peak(p - body.xyz) > 2e-11 or min(dmin[k] for k in ("0-1", "0-2", "1-3")) <= g.LIMIT:
        raise ValueError("CAD reconstruction changed interfaces")
    return dict(nearest_angstrom=dmin, **body.summary())


def independent(sim, body):
    """Integrate a short prefix with direct support contacts at every step."""
    design, trial, t, _ = sim
    a, b = body.meshing(design.mount, trim=False)

    def read(x, y):
        f = c.scan(a, b, [(x, y)])[0]
        ga, gb = body.drive, body.output
        ta = c.scan(ga.tube, ga.gear, [(0.0, x - design.input_tube * 2 * np.pi)])[0]
        tb = c.scan(gb.tube, gb.gear, [(0.0, y - design.output_tube * 2 * np.pi)])[0]
        return f[5] + tb[5], f[4] + ta[5]

    inertia = body.output.inertia
    step = trial.end / trial.steps
    rate = abs(trial.load / (trial.omega * TORQUE * inertia))
    w = 0.0 if trial.cold else trial.omega
    phase = t[0, 2]
    torque, drive_torque = read(t[0, 1], phase)
    input_angle = t[0, 1]
    net = 0.0
    observed = 0.0
    last = t[0, 6]
    errors = []
    work = 0.0
    for row in t[1:]:
        mid = w + 0.5 * step * torque / inertia
        next_mid = mid * np.exp(-rate * step)
        work += 0.5 * inertia * (mid**2 - next_mid**2)
        phase += 0.5 * step * (mid + next_mid)
        torque, drive_new = read(row[1], phase)
        net -= 0.5 * (row[1] - input_angle) * (drive_torque + drive_new)
        observed -= 0.5 * (row[1] - input_angle) * (last + row[6])
        input_angle, drive_torque, last = row[1], drive_new, row[6]
        w = next_mid + 0.5 * step * torque / inertia
        errors.append(
            (abs(row[2] - phase), abs(row[3] - w), abs(row[4] - work), abs(net - observed))
        )
    return np.max(errors, 0)


def checks(pair, body):
    errors = []
    n = 0
    for i, (cold, load) in enumerate(((False, 360.0), (True, -810.0))):
        design = d.Design(g.Mount(1.375, 1.5, 0.125), -0.0125, 0.17, -0.08)
        trial = d.Run(18.0, load, cold, pitches=1, start=i * 0.5)
        sim = d.solve(design, trial, pair)
        n += len(sim.trace[:96]) - 1
        errors.append(independent(sim._replace(trace=sim.trace[:96]), body))
        if len(sim.trace) < 96 or d.summarize(sim)["relative_error"] > 0.001:
            raise ValueError("Early stop or work balance failure")
    angle, speed, work, motor = map(float, np.max(errors, axis=0))
    item = dict(
        steps=n, angle_radian=angle, speed_radian_ps=speed, work_ev=work, contact_work_ev=motor
    )
    print("reference steps", item, flush=True)
    if max(angle, speed, work, motor) > 1e-5:
        raise ValueError("Disagreement with direct support integration")
    return item


def compute():
    body = g.assembly()
    pair = shafts.load()
    return dict(
        provenance=receipt(),
        geometry=coverage(body),
        interpolation=supports(pair),
        contacts=fields(body),
        reference=checks(pair, body),
    )


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return abs(a - b) <= 1e-8 * max(1.0, abs(a))
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    answer = compute()
    if not args.verify and not args.out.exists():
        atomic_json(args.out, answer)
    if not same(json.loads(args.out.read_bytes()), answer):
        raise ValueError("Changes to the reference calculations")
    print(digest(args.out))
