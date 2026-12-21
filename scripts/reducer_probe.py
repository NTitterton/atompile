"""Explore 4:1 failures outside the frozen grid. No model fitting or benchmark updates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from atompile.fetch import atomic_json, digest
from atompile.rotors import ReducerRig
from nanollm.gears import tandem
from nanollm.gears.large import Mount
from nanollm.gears.parts import Mesh
from nanollm.transmission import coupled, reducer


@dataclass(frozen=True)
class Design:
    span: float
    axial: float
    program: int
    stagger: float | None = None
    load: int = 1620
    gain: float = 1.0
    pitch: int = 150


def screen(name):
    if name == "spacing":
        return [
            Design(*args)
            for args in product(
                [120.25, 121.25, 122.25, 123.25, 124.25], [-7.0, -3.5, 0.0, 3.5, 7.0], [9, 15, 0]
            )
        ]
    if name == "second":
        return [
            Design(*args)
            for args in product(
                [121.25, 121.75, 122.25, 122.75, 123.25], [0.0, 3.5, 7.0], [9, 15], [0.5, 0.25]
            )
        ]
    if name == "motor":
        # The half-pitch pair at 122.75 A missed only the settled speed gate.
        # Price the additional torque in the full input work and retain unit-gain controls.
        return [
            Design(span, z, 9, 0.5, load, gain)
            for span, z, load, gain in product(
                [122.5, 122.75, 123.0], [0.0, 3.5, 7.0], [1620, 1080], [1.0, 1.1, 1.2, 1.3]
            )
        ]
    raise ValueError("Unknown exploratory screen")


def meshes(rig, indices):
    menu = reducer.programs(reducer.config())
    return {
        j: Mesh(rig.part("S8", menu[j][0]).part, rig.part("S32", menu[j][1]).part) for j in indices
    }


def simulate(mesh, case, *, pitches=8, dt=0.02, start=0, dx=0.0, dz=0.0, scale=1.0, cold=False):
    request = reducer.OperatingPoint((case.load,), case.pitch, dt, 8, start, dx, dz, scale)
    d, z = case.span, case.axial
    if case.stagger is not None:
        # Mate rotations differ by the negative of the driver stagger in tooth pitches.
        mesh = tandem.assemble(
            mesh, tandem.Mount(d, z, 0, second=-z, stagger=case.stagger, separation=100.0)
        )
    result, _ = coupled.run(
        mesh, Mount(d, z, 0), request, pitches=pitches, gain=case.gain, cold=cold
    )
    return result


def metrics(run):
    fields = (
        "status",
        "steps",
        "failures",
        "credit",
        "ratio_fraction",
        "throughput",
        "late_throughput",
        "peak_reaction_nn",
        "peak_phase_teeth",
        "min_r_over_sigma",
        "energy_error_fraction",
        "positive_work_ev",
        "load_work_ev",
        "delta_energy_ev",
        "delivery_fraction",
    )
    return {key: run.get(key) for key in fields}


def probe(rig, name, folder, workers):
    cases = screen(name)
    parts = meshes(rig, {s.program for s in cases})
    context = dict(snapshot=rig.sha256, probe=digest(Path(__file__)), screen=name, pitches=8)

    def run_one(ix):
        case = cases[ix]
        target = folder / name / f"{ix:03}.json"
        key = dict(context, case=asdict(case))
        if target.exists():
            row = json.loads(target.read_bytes())
            if row["key"] != key:
                raise ValueError(f"Incompatible saved case {target}")
            return row["run"]
        run = simulate(parts[case.program], case)
        atomic_json(target, dict(key=key, run=run))
        return run

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ix, run in enumerate(pool.map(run_one, range(len(cases)))):
            key = asdict(cases[ix])
            rows.append(dict(case=key, **metrics(run)))
            print(
                name,
                ix,
                run["status"],
                round(run.get("late_throughput") or 0, 3),
                round(run.get("peak_reaction_nn") or 0, 3),
                run["failures"] or "pass",
                flush=True,
            )
    return dict(
        context,
        status=dict(Counter(r["status"] for r in rows)),
        passes=sum(not r["failures"] for r in rows),
        rows=rows,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument(
        "--screens",
        nargs="+",
        choices=("spacing", "second", "motor"),
        default=["spacing", "second", "motor"],
    )
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--runs", type=Path, default=Path("runs/reducer-probe"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not 1 <= args.workers <= 8 or len(set(args.screens)) != len(args.screens):
        ap.error("Use 1 to 8 workers and unique screens")
    rig = ReducerRig(args.snapshot, sha256=args.sha256)
    reports = [probe(rig, name, args.runs, args.workers) for name in args.screens]
    atomic_json(args.out, {r["screen"]: r for r in reports})


if __name__ == "__main__":
    main()
