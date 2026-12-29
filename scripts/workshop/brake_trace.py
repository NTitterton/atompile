"""Independently check a brake measurement against every step of a public trajectory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from atompile import brake
from atompile.fetch import digest
from atompile.snapshot import Snapshot
from nanollm.gears import dynamics, parts, tandem
from nanollm.mechanics import EV_TO_PN_NM
from nanollm.transmission import torque
from nanollm.workshop import shims
from nanollm.workshop import tooth_rows as motions

DATA = Path("artifacts/experiments/mounting-repeats")
PIN = "56798bb3d20317897c8b071003dec20313e74e6c87ba6fb7d194e1b42e7aa367"
PANEL = {"train": 0.02, "resolution": 0.005, "quarter": 0.00125}
SITE = 4
LETTER = 4
CASES = ("warm_forward", "warm_reverse", "cold_forward", "cold_reverse")


def integrated(y, velocity, contact, inertia, dt, sign):
    """Undo the contact kicks and measure the brake impulse at each step.

    There is no drag parameter in this calculation. It reconstructs both velocities
    using the torque at each endpoint of an integration step.
    """
    if (
        y.ndim != 1
        or min(len(y), len(velocity), len(contact)) < 2
        or y.shape != velocity.shape
        or velocity.shape != contact.shape
        or sign not in (-1, 1)
        or not all(math.isfinite(k) and k > 0 for k in (inertia, dt))
        or not all(np.isfinite(k).all() for k in (y, velocity, contact))
    ):
        raise ValueError("Invalid trace")
    first = velocity[:-1] + (0.5 * dt / inertia) * contact[:-1]
    last = velocity[1:] - (0.5 * dt / inertia) * contact[1:]
    speeds = sign * 0.5 * (first + last)
    residual = float(np.max(np.abs(np.diff(y) - dt * sign * speeds)))
    if residual > 2e-13:
        raise ValueError("Inconsistent half drifts")
    elapsed = dt * len(speeds)
    impulse = sign * inertia * (first - last)
    work = float(np.dot(impulse, speeds))
    average = float(impulse.sum()) / elapsed
    mean = float(speeds.mean())
    uniform = average * mean * elapsed
    if work <= 0 or np.min(impulse * speeds) < -1.0e-15:
        raise ValueError("Nonresistive load")
    return dict(
        mean_speed_rad_ps=mean,
        mean_torque_pN_nm=average * EV_TO_PN_NM,
        power_nW=EV_TO_PN_NM * work / elapsed,
        uniform_eV=uniform,
        variable_eV=work - uniform,
        variable_share=(work - uniform) / work,
        rms_deviation_rad_ps=float(speeds.std()),
    ), residual


def launch(machine, case, mode, row):
    pair, mount, duty = motions.setup(machine, case, mode)
    if row["drive"] == "speed":
        mesh, shifted = motions.speed_mesh(pair, mount, duty)
        motion = tandem.run(
            mesh,
            shifted.shift(case["span_delta"], case["axial_delta"]),
            load_pn_nm=case["load_pn_nm"],
            pitch_ps=case["pitch_ps"],
            pitches=mode["pitches"],
            dt=mode["dt"],
            cold=case["cold"],
            scale=case["scale"],
        )
        result = motion.metrics
        y, velocity, contact = motion.trace[:, [2, 3, 7]].T
    else:
        result, trace = torque.run(
            pair, mount, duty, pitches=mode["pitches"], cold=case["cold"], record=True
        )
        y, velocity, contact = trace[:, [2, 4, 11]].T
    if (
        result["status"] != "completed"
        or len(y) != row["steps"] + 1
        or any(
            result[k] != row[k]
            for k in (
                "status",
                "ratio_fraction",
                "steps",
                "load_work_ev",
                "elapsed_ps",
                "initial_phase_teeth",
                "positive_work_ev",
                "energy_error_ev",
                "dt_ps",
            )
        )
    ):
        raise ValueError("Different physical launch")
    m = pair.follower.inertia
    summary = brake.measurement(row, moment_da_a2=m)
    derived, residual = integrated(
        y,
        velocity,
        contact,
        m * dynamics.INERTIA_CONVERSION,
        row["dt_ps"],
        -int(math.copysign(1.0, row["load_pn_nm"])),
    )
    error = {k: abs(derived[k] - v) for k, v in summary.items()}
    if not all(
        math.isclose(derived[k], v, rel_tol=1.0e-7, abs_tol=1.0e-9) for k, v in summary.items()
    ):
        raise ValueError(f"Brake measurements disagree {error}")
    return dict(
        id=row["id"],
        drive=row["drive"],
        case=row["case"],
        steps=row["steps"],
        admissible=row["admissible"],
        load_pn_nm=row["load_pn_nm"],
        step_limit_ps=mode["dt"],
        measured=summary,
        absolute_errors=error,
        max_drift_mismatch_rad=residual,
    )


def run(folder):
    db = Snapshot(folder, sha256=PIN)
    site = shims.sites()["train"][SITE]
    machines = shims.choices(site)
    machine = machines[LETTER]
    index = list(dict.fromkeys(machines)).index(machine)
    names = {f"{p}.{SITE:04d}": dt for p, dt in PANEL.items()}
    saved = [
        r
        for batch in db.batches("measurements", "train")
        for r in batch.to_pylist()
        if r["id"] in names and r["candidate"] == index
    ]
    records = {(r["id"], r["drive"], r["case"]): r for r in saved}
    if len(records) != 24 or len(records) != len(saved):
        raise ValueError("Wrong case count")
    results = []
    for key, dt in names.items():
        mode = dict(pitches=16, dt=dt)
        for drive in motions.DRIVES:
            for label, case in zip(CASES, site.trials(), strict=True):
                row = records[key, drive, label]
                if (
                    row["pitch_ps"] != case["pitch_ps"]
                    or row["load_pn_nm"] != case["load_pn_nm"]
                    or case["cold"] is not row["cold"]
                ):
                    raise ValueError("Different operating conditions")
                results.append(launch(machine, case, mode, row))
        print(key, "checked", flush=True)
    kernels = {
        "speed": Path(dynamics.__file__).with_name("_trajectory.so"),
        "contacts": parts.LIBRARY,
        "torque": torque.LIBRARY,
    }
    return dict(
        version="brake-trace-v1",
        dataset=PIN,
        script=digest(Path(__file__)),
        reader=digest(Path(brake.__file__)),
        kernels={k: digest(v) for k, v in kernels.items()},
        site=SITE,
        letter="E",
        installation=site.vector,
        design=machine.vector,
        launches=len(results),
        steps=sum(r["steps"] for r in results),
        max_absolute_errors={
            k: max(r["absolute_errors"][k] for r in results) for k in results[0]["measured"]
        },
        comparisons=results,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DATA)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path)
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.record and args.record.exists():
        p.error("Choose a new receipt")
    doc = run(args.folder)
    if args.verify and doc != json.loads(args.verify.read_bytes()):
        raise ValueError("Different report")
    if args.record:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    print(doc["steps"], doc["max_absolute_errors"])


if __name__ == "__main__":
    main()
