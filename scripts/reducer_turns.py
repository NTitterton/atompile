"""Check the five exploratory 4:1 successes and their paired controls over 32 pitches."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import reducer_probe as probe

from atompile.fetch import atomic_json, digest
from atompile.rotors import ReducerRig
from nanollm.gears import tandem
from nanollm.gears.large import Mount
from nanollm.transmission import coupled, reducer

CANDIDATES = (21, 22, 25, 61, 69)
SELECTED = (21, 25)
ARMS = ("staggered", "single", "aligned", "original_torque")
STEPS = (0.02, 0.01, 0.005)


@dataclass(frozen=True)
class Trial:
    candidate: int
    arm: str
    setup: int
    condition: str
    design: probe.Design
    dt: float
    start: int = 0
    dx: float = 0.0
    dz: float = 0.0
    scale: float = 1.0


def conditions(case):
    yield 0, "nominal", case, {}
    rng = np.random.default_rng([991030, case.load])
    for slot in range(1, 9):
        errors = dict(
            start=2 * int(rng.integers(4)) + 1,
            dx=round(float(rng.uniform(-0.25, 0.25)), 6),
            dz=round(float(rng.uniform(-0.9, 0.9)), 6),
            scale=round(float(rng.uniform(0.99, 1.01)), 6),
        )
        if slot <= 4:
            yield slot, "mount", case, errors
        elif slot <= 6:
            yield slot, "overload", replace(case, load=round(case.load * 1.2), pitch=120), errors
        else:
            yield slot, "reverse", replace(case, load=-case.load), errors


def plan():
    designs = probe.screen("motor")
    for dt in STEPS:
        for i in CANDIDATES:
            yield Trial(i, "staggered", 0, "nominal", designs[i], dt)
    for i in SELECTED:
        for slot, label, case, errors in conditions(designs[i]):
            arms = (
                case,
                replace(case, stagger=None),
                replace(case, stagger=0.0),
                replace(case, gain=1.0),
            )
            for arm, machine in zip(ARMS, arms, strict=True):
                if slot == 0 and arm == "staggered":
                    # The 20 fs nominal trajectory already appears in the convergence series.
                    continue
                yield Trial(i, arm, slot, label, machine, STEPS[0], **errors)


def check_selection(folder, sha):
    successes = {}
    designs = probe.screen("motor")
    for i, d in enumerate(designs):
        saved = json.loads((folder / "motor" / f"{i:03}.json").read_bytes())
        if saved["key"] != dict(
            snapshot=sha,
            probe=digest(Path(probe.__file__)),
            screen="motor",
            pitches=8,
            case=asdict(d),
        ):
            raise ValueError("Inconsistent short trial")
        r = saved["run"]
        if r["admissible"]:
            successes[i] = r["credit"]
    chosen = tuple(
        max((i for i in successes if designs[i].load == load), key=successes.get)
        for load in (1080, 1620)
    )
    if tuple(successes) != CANDIDATES or chosen != SELECTED:
        raise ValueError("These are not the five original cases and two frozen selections")


@dataclass(frozen=True)
class TurnPoint(reducer.OperatingPoint):
    """Only the engineering follow-up adds a 5 fs convergence check."""

    def __post_init__(self):
        if self.dt_ps not in STEPS:
            raise ValueError("Unknown full-turn step")
        # Let the original benchmark validate the unchanged physical constraints.
        reducer.OperatingPoint(**dict(asdict(self), dt_ps=max(0.01, self.dt_ps)))


def point(trial):
    d = trial.design
    return TurnPoint((d.load,), d.pitch, trial.dt, 8, trial.start, trial.dx, trial.dz, trial.scale)


def execute(mesh, trial):
    d = trial.design
    if d.stagger is not None:
        mesh = tandem.assemble(
            mesh,
            tandem.Mount(d.span, d.axial, 0, second=-d.axial, stagger=d.stagger, separation=100.0),
        )
    run, _ = coupled.run(
        mesh,
        Mount(d.span, d.axial, 0),
        point(trial),
        pitches=32,
        gain=d.gain,
        cold=trial.condition == "reverse",
    )
    return run


def compute(rig, folder, workers):
    trials = list(plan())
    if len(trials) != 85 or len(set(trials)) != 85:
        raise ValueError("Unpaired full-turn checks")
    mesh = probe.meshes(rig, {9})[9]
    context = dict(
        snapshot=rig.sha256,
        script=digest(Path(__file__)),
        probe=digest(Path(probe.__file__)),
        pitches=32,
    )

    def one(ix):
        trial = trials[ix]
        target = folder / f"{ix:03}.json"
        key = dict(context, trial=asdict(trial))
        if target.exists():
            saved = json.loads(target.read_bytes())
            if saved["key"] != key:
                raise ValueError(f"Different full-turn trial in {target}")
            return saved["run"]
        run = execute(mesh, trial)
        atomic_json(target, dict(key=key, run=run))
        return run

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as threads:
        for i, r in enumerate(threads.map(one, range(len(trials)))):
            trial = trials[i]
            measured = {
                k: r.get(k)
                for k in (
                    "follower_turns",
                    "torque_pn_nm",
                    "net_work_ev",
                    "ideal_work_ev",
                    "mount_heat_ev",
                    "work_vs_ideal",
                    "admissible",
                    "elapsed_ps",
                )
            }
            rows.append(dict(trial=asdict(trial), **probe.metrics(r), **measured))
            print(
                i,
                trial.candidate,
                trial.arm,
                trial.condition,
                trial.setup,
                trial.dt,
                r["status"],
                round(r.get("late_throughput") or 0, 3),
                round(r.get("peak_reaction_nn") or 0, 3),
                r["failures"] or "pass",
                flush=True,
            )
    return dict(context, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--runs", type=Path, default=Path("runs/reducer-turns-v1"))
    ap.add_argument(
        "--verify-selection", type=Path, help="Check the original host's stored short runs"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if not 1 <= args.workers <= 8:
        ap.error("Use 1 to 8 workers")
    rig = ReducerRig(args.snapshot, sha256=args.sha256)
    if args.verify_selection:
        check_selection(args.verify_selection, rig.sha256)
    if any(p.resolve().is_relative_to(args.snapshot.resolve()) for p in (args.out, args.runs)):
        ap.error("Keep results outside the original snapshot")
    atomic_json(args.out, compute(rig, args.runs, args.workers))


if __name__ == "__main__":
    main()
