"""Repeat selected library motions at shorter integration steps from the same geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from atompile.pair import prescribed
from atompile.rotors import Rig
from nanollm.gears import dynamics


def repeat(pair, row, divisor):
    observation, trace = prescribed(pair, dict(row, dt_ps=row["dt_ps"] / divisor))
    if trace is None or observation["initial_phase_teeth"] is None:
        raise ValueError("A seated start is required for this check")
    if len(trace) != observation["steps"] + 1 or not np.isfinite(trace).all():
        raise ValueError("Incomplete drive")
    # Retain samples at whole pitch times for comparing motion before the first collision.
    tick = round(row["pitch_ps"] / observation["dt_ps"])
    if not np.isclose(observation["dt_ps"] * tick, row["pitch_ps"], rtol=0, atol=1e-12):
        raise ValueError("Incommensurate pitch and step")
    # time, driver angle, output angle, velocity, phase error, ..., gap, reaction.
    cols = {name: i for i, name in enumerate(dynamics.COLUMNS)}
    return dict(
        divisor=divisor,
        **{
            k: observation[k]
            for k in (
                "initial_phase_teeth",
                "dt_ps",
                "steps",
                "status",
                "admissible",
                "min_r_over_sigma",
                "peak_phase_teeth",
                "peak_reaction_nn",
                "delivery_fraction",
                "energy_error_fraction",
                "utility",
            )
        },
        peak_at_ps=float(trace[np.argmax(trace[:, cols["reaction_nn"]]), 0]),
        follower_angle_rad=trace[::tick, 2].tolist(),
    )


def study(rig, rows):
    for idx in rows:
        row = rig.row("library_motion", "test", idx)
        pair = rig.measured(row)
        samples = []
        for divisor in (1, 2, 4, 8):
            obs = repeat(pair, row, divisor)
            samples.append(obs)
            print(
                idx,
                obs["dt_ps"],
                obs["status"],
                obs["admissible"],
                round(obs["peak_reaction_nn"], 4),
                flush=True,
            )
        yield dict(
            index=idx,
            pair=row["pair"],
            request_id=row["request_id"],
            candidate=row["candidate"],
            challenge=row["challenge"],
            support_nn=row["support_nn"],
            pitch_ps=row["pitch_ps"],
            cold_start=row["cold_start"],
            original_status=row["status"],
            original_pass=row["admissible"],
            samples=samples,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("snapshot", type=Path)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[2343, 5343, 6911])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if min(args.rows) < 0 or len(set(args.rows)) != len(args.rows):
        ap.error("Use unique non-negative test row indices")
    rig = Rig(args.snapshot, sha256=args.sha256)
    report = dict(
        snapshot=rig.sha256,
        script=digest(Path(__file__)),
        table="library_motion",
        split="test",
        rows=list(study(rig, args.rows)),
    )
    atomic_json(args.out, report)
    print(
        json.dumps(
            {r["index"]: [int(x["admissible"]) for x in r["samples"]] for r in report["rows"]}
        )
    )


if __name__ == "__main__":
    main()
