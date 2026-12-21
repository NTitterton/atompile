"""Check snapshot geometry, sparse contacts and a fixed sample of independent drives."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json
from atompile.pair import replay
from atompile.rotors import MOTIONS, ReducerRig, Rig, splits_for
from nanollm.gears.parts import OBSERVABLES
from nanollm.synthesis import space


def compare(pair):
    g = pair.graph()
    ij = g["contact_index"]
    n = int(g["driver_count"])
    if not ((ij[:, 0] < n) & (ij[:, 1] >= n)).all():
        raise ValueError("Cross edges do not follow the driver-first ordering")
    a, b = g["positions_angstrom"][ij].transpose(1, 0, 2)
    f = g["force_on_follower_ev_a"]

    def torque(x, y):
        return (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum()

    d = g["distance_angstrom"]
    calculated = np.r_[
        g["energy_ev"].sum(),
        f.sum(axis=0),
        torque(a, -f),
        torque(b - [pair.mount.span, 0, pair.mount.axial], f),
        d.min(initial=1000),
        (d / g["sigma_angstrom"]).min(initial=1000),
    ]
    reference = pair.mesh.contacts(pair.pose, scale=pair.scale)
    np.testing.assert_allclose(calculated, reference, atol=1e-8, rtol=1e-10)
    return len(d), np.abs(calculated - reference)


def references(rig, name, split):
    base = {}
    fields = ("window_id", "pair", "center_distance_angstrom", "center_axial_angstrom")
    for batch in rig.table(name, split).iter_batches(columns=fields):
        for prompt in batch.to_pylist():
            if base.setdefault(prompt["window_id"], prompt) != prompt:
                raise ValueError("Ambiguous mounting window")
    return base


def check_mount(rig, ref, row):
    if row["pair"] != ref["pair"]:
        raise ValueError("Window and program use different parts")
    driver, follower = ref["pair"].split("-")
    codes = row["codes"]
    a, b, x, z, k = [int(s[1:]) for s in codes]
    if (
        codes != space.program_codes((a, b, x, z, k))
        or (driver, a) not in rig.lookup
        or (follower, b) not in rig.lookup
        or x >= len(space.SPACING)
        or z >= len(space.AXIAL)
        or k >= int(follower[1:])
        or not 0 <= row["driver_start"] < int(driver[1:])
        or row["follower_start"] != (k - row["driver_start"]) % int(follower[1:])
        or (row["status"] == "unseated") != (row["initial_phase_teeth"] is None)
    ):
        raise ValueError("Unknown cut, registration or seating")
    d = round(ref["center_distance_angstrom"] + space.SPACING[x], 6) + row["spacing_error_angstrom"]
    h = ref["center_axial_angstrom"] + space.AXIAL[z] + row["axial_error_angstrom"]
    if not math.isclose(row["span_angstrom"], d, abs_tol=1e-12, rel_tol=0) or not math.isclose(
        row["axial_angstrom"], h, abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Window or perturbation was applied twice or omitted")


def audit(rig, tables, *, drives=False):
    if len(rig.lookup) != (8 if isinstance(rig, ReducerRig) else 88):
        raise ValueError("Incomplete collection")
    for key, edit in rig.lookup:
        v = rig.part(key, edit)
        original = rig.part(key, 0)
        if (
            v.part.origin != original.part.origin
            or not np.array_equal(
                v.part.atoms.xyz[: len(v.retained)], original.part.atoms.xyz[v.retained]
            )
            or not np.array_equal(
                v.part.atoms.numbers[: len(v.retained)], original.part.atoms.numbers[v.retained]
            )
        ):
            raise ValueError("Retained atoms changed")
    stats = {}
    n = 0
    maxima = np.zeros(8)
    reruns = []
    for name in tables:
        for split in splits_for(name):
            panels = ("assembly", "library") if name == "assembly_edits" else (name.split("_")[0],)
            refs = {key: references(rig, key + "_prompts", split) for key in panels}
            seen = set()
            states = Counter()
            i = 0
            for batch in rig.table(name, split).iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    panel = panels[int(row.get("panel") == "fresh")]
                    check_mount(rig, refs[panel][row["window_id"]], row)
                    cold = row.get("cold_start", row.get("condition") == "rest")
                    group = (row["pair"], row["status"], cold, row.get("refined"), row.get("panel"))
                    states[row["status"]] += 1
                    if group not in seen:
                        seen.add(group)
                        pair = rig.measured(row)
                        count, err = compare(pair)
                        maxima = np.maximum(maxima, err)
                        n += count
                        if drives and split == "test":
                            result, trace = replay(pair, row)
                            reruns.append(
                                dict(
                                    table=name,
                                    index=i,
                                    pair=row["pair"],
                                    cold=cold,
                                    recorded=row["status"],
                                    actual=result["measurements"]["status"],
                                    steps=result["measurements"]["steps"],
                                    differences=result["differences"],
                                )
                            )
                            del trace
                    i += 1
            stats[f"{name}/{split}"] = dict(rows=i, states=states, contact_checks=len(seen))
            print(name, split, i, len(seen), "contact graphs", len(reruns), "drives", flush=True)
    return dict(
        snapshot=rig.sha256,
        rotors=len(rig.lookup),
        tables=stats,
        mounts=sum(v["rows"] for v in stats.values()),
        sampled_poses=sum(v["contact_checks"] for v in stats.values()),
        contact_edges=n,
        max_abs_error=dict(zip(OBSERVABLES, maxima.tolist(), strict=True)),
        reruns=reruns,
        different=sum(bool(run["differences"]) for run in reruns),
        steps=sum(run["steps"] for run in reruns),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--sha256", required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--tables", choices=MOTIONS, nargs="+", default=MOTIONS)
    source.add_argument(
        "--reducer",
        action="store_true",
        help="Check the eight 4:1 parts and every S8-S32 placement",
    )
    p.add_argument(
        "--replay", action="store_true", help="Re-simulate the first test case in every stratum"
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    cls = ReducerRig if args.reducer else Rig
    result = audit(
        cls(args.snapshot, sha256=args.sha256),
        ("reducer_motion",) if args.reducer else args.tables,
        drives=args.replay,
    )
    if args.report:
        atomic_json(args.report, result)
    print(
        json.dumps({k: v if k != "reruns" else len(v) for k, v in result.items() if k != "tables"})
    )
