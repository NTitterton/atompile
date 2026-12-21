"""Refine fixed gear cases, integrate an unconstrained output angle and replay in LAMMPS."""

import argparse
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json
from nanollm.gears.dynamics import COLUMNS, drive, replay
from nanollm.gears.load import follow, refined
from nanollm.gears.parts import OBSERVABLES, Mesh
from nanollm.gears.surface import Grid
from nanollm.lammps import Simulator

CASES = (("P6-P6", 31.65, 0.0, 600), ("B8-B8", 59.25, 2.0, 1200), ("S8-S16", 81.0, 0.0, 1800))


def check(name, span, axial, load, out):
    mesh = Mesh.parse(name)
    grid = Grid(mesh, 0)
    coarse = follow(grid, grid.poses(span, axial), load)
    direct, at_root = refined(grid, span, axial, load)
    case = dict(
        mesh=name,
        span_angstrom=span,
        axial_angstrom=axial,
        load_pn_nm=load,
        coarse=coarse.metrics(),
        refined=direct.metrics(),
        max_abs_phase_difference_teeth=float(np.max(abs(coarse.phase - direct.phase))),
        max_torque_residual_ev=float(np.max(abs(at_root[:, 5] + direct.resisting_ev))),
    )
    motion = []
    for dt in (0.02, 0.01):
        result = drive(mesh, span, axial, 0, load, pitch_ps=18.0, dt=dt, pitches=2)
        motion.append(result.metrics)
    case["motion"] = motion
    trace = result.trace
    np.savez_compressed(out / f"{name}.npz", trace=trace, columns=COLUMNS)
    # Include the seven strongest contacts, not only comfortable poses.
    pick = np.unique(
        np.r_[np.linspace(0, len(trace) - 1, 21, dtype=int), np.argsort(trace[:, 8])[:7]]
    )
    controls = np.column_stack((trace[pick, 1:3], np.tile([span, axial], (len(pick), 1))))
    poses = np.concatenate((controls, mesh.poses(grid.turn[::6], direct.phase[::6], span, axial)))
    reference = replay(Simulator.local(), mesh, poses)
    predicted = mesh.contacts(poses)
    delta = np.abs(reference - predicted[:, :6])
    case["replay"] = {
        "frames": len(poses),
        "min_r_over_sigma": float(predicted[:, 7].min()),
        "max_abs_error": dict(zip(OBSERVABLES[:6], delta.max(0).tolist(), strict=True)),
        "max_abs_reference": dict(
            zip(OBSERVABLES[:6], np.abs(reference).max(0).tolist(), strict=True)
        ),
    }
    return case


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path(".local/motion"))
    p.add_argument("--report", type=Path, default=Path("reports/gear-checks.json"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report = []
    for record in CASES:
        item = check(*record, args.out)
        report.append(item)
        print(
            item["mesh"], item["replay"]["max_abs_error"], item["motion"][-1]["status"], flush=True
        )
    atomic_json(args.report, report)
