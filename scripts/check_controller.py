"""Verify new per-reading torque commands against uninterrupted batch integrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atompile.fetch import atomic_json, digest
from nanollm.transmission import controller as ctrl
from nanollm.transmission import governor as gv
from nanollm.transmission import governor_data as gd

COMMANDS = (0.3, 1.05, 0.0, 1.5, 1.2, 0.87, 0.199, 1.5)


def compare(bench, q, repeats=6):
    """Choose new gains. Compare every step with the original one-call solver on this host."""
    a, b = (v.packed() for v in bench._assembly.pair(q))
    p, _, stride = ctrl.settings(q)
    gains = np.tile(np.asarray(COMMANDS), repeats)
    n = stride * len(gains)
    if not 0 < n <= 4800 * stride:
        raise ValueError("Invalid comparison length")
    with bench.launch(q["id"]) as drive:
        for action in gains:
            drive.step(action)
            if drive.done:
                break
        values = drive.trace()
    control = np.empty((n + 1, 18), np.float64)
    m = gv.integrator()(len(a), a, len(b), b, p, n, stride, len(gains), gains, control)
    if m < 1 or len(values) != m or not np.array_equal(control[:m], values):
        raise ValueError("Changed per-step behavior on " + q["id"])
    return dict(
        id=q["id"],
        dt_ps=q["dt_ps"],
        load=q["load_pn_nm"],
        clock=q["clock"],
        steps=m - 1,
        trajectory=gv.signature(values),
    )


def replay(bench, library, key):
    """On the original build, recover all actions, endpoint observations and grades."""
    t = library[key]
    with bench.launch(key) as drive:
        for i in range(len(t) + 1):
            state = drive.observation
            if any(state[k] != a[i] for k, a in t.state.items()):
                raise ValueError(
                    f"Different saved trajectory at reading {i}. Check compiler and CPU."
                )
            if i == len(t):
                break
            choice = drive.reference()
            if choice != t.action[i]:
                raise ValueError("Different motor command")
            drive.step(choice)
        result = drive.result
        if (
            result is None
            or result["failures"] != t.info["failures"].split()
            or any(
                t.info[k] != result[k]
                for k in (
                    "admissible",
                    "steps",
                    "throughput",
                    "late_throughput",
                    "load_work_ev",
                    "positive_work_ev",
                    "peak_phase_teeth",
                    "energy_error_fraction",
                    "action_sha256",
                    "peak_reaction_nn",
                    "min_r_over_sigma",
                    "status",
                    "mount_heat_ev",
                )
            )
        ):
            raise ValueError("Different score for a replayed trajectory")
        return dict(
            id=key,
            steps=drive.steps,
            commands=len(drive.actions),
            actions=result["action_sha256"],
            passed=result["admissible"],
            failed=result["failures"],
        )


def audit(folder, sha, archived):
    bench = ctrl.Bench(folder, sha256=sha)
    groups = {}
    for q in bench.requests():
        groups.setdefault((q["clock"], q["dt_ps"], q["load_pn_nm"]), q)
    if len(groups) != 16:
        raise ValueError("Expected both commands at two steps on four orientations")
    rows = [compare(bench, groups[k]) for k in sorted(groups)]
    result = dict(
        manifest=sha,
        stepper=digest(ctrl.C),
        reference=digest(gv.LIBRARY.with_name("governor.c")),
        gains=list(COMMANDS),
        repeats=6,
        steps=sum(x["steps"] for x in rows),
        comparisons=rows,
    )
    if archived:
        library = gd.Library(folder, sha256=sha)
        result["replays"] = [
            replay(
                bench,
                library,
                bench.requests(
                    index=0, seating="free", speed="at-rest", dt_ps=0.005, load_pn_nm=sign
                )[0]["id"],
            )
            for sign in (-1620, 1620)
        ]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--archived", action="store_true", help="Require exact original Mac trajectories"
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    results = audit(a.folder, a.sha256, a.archived)
    if a.out is not None:
        if not a.out.exists():
            atomic_json(a.out, results)
        if json.loads(a.out.read_bytes()) != results:
            raise ValueError("Changed controller comparison")
    print(results["steps"], len(results["comparisons"]), len(results.get("replays", [])))
