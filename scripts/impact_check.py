"""Replay the failed and retained preparations on a second host with LAMMPS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from settle import independent

from atompile.fetch import atomic_json, digest
from nanollm.gears import descent, interface, segment
from nanollm.lammps import Simulator

ATTEMPTS = (
    ("spark", 690, "impact-690"),
    ("spark", 691, "impact"),
    ("spark", 692, "impact-692"),
    ("mac", 691, "impact-mac"),
    ("spark", 691, "impact-staged"),
    ("spark", 691, "impact-open"),
)


def lengths(frame, x):
    left, right = frame.bonds.T
    cutoff = np.where(frame.numbers[left] + frame.numbers[right] == 12, 2.0, 1.8)
    after = np.linalg.norm(x[left] - x[right], axis=1)
    before = np.linalg.norm(frame.xyz[left] - frame.xyz[right], axis=1)
    return [
        dict(
            sites=[int(i), int(j)],
            source=[int(frame.source[i]), int(frame.source[j])],
            elements=[int(frame.numbers[i]), int(frame.numbers[j])],
            support=[bool(frame.bushing[i]), bool(frame.bushing[j])],
            initial_angstrom=float(before[idx]),
            final_angstrom=float(after[idx]),
            cutoff_angstrom=float(cutoff[idx]),
        )
        for idx in np.flatnonzero(after >= cutoff)
        for i, j in [frame.bonds[idx]]
    ]


def audit(sim, root, folder, host, start, method):
    src = folder / "relaxed.json"
    report = json.loads(src.read_bytes())
    path = folder / "relaxed.npz"
    recipe = report["recipe"]
    expected = dict(**segment.inputs(root, start, sim), limit=1000)
    for k in ("library", "executable"):
        if host == "spark":
            expected[k] = recipe[k]
    if (
        recipe != expected
        or report.get("preparation")
        != {"direct": None, "damped": descent.protocol(), "opened": interface.parameters()}[method]
        or digest(path) != report["sha256"]
    ):
        raise ValueError("Wrong input, program or geometry")
    frame = segment.from_pair(root, start)
    pairs = interface.nonparent(frame, frame.xyz)
    separation = {}
    with np.load(path, allow_pickle=False) as data:
        x = data["positions"]
        mask = data["mask"]
        f = data["force"]
        trace = data["trace"]
        if method == "opened":
            initial, expected_contacts, refs, metrics = interface.seed(frame)
            if (
                pairs != expected_contacts
                or refs != report["separation"]["input_pairs"]
                or not np.allclose(initial, data["opened"], rtol=0, atol=1e-9)
            ):
                raise ValueError("Different initial contact opening")
            separation = dict(
                input_pairs=refs,
                opened=metrics,
                maximum_seed_error_angstrom=float(abs(initial - data["opened"]).max()),
            )
    # The elementary rotations used to re-create the pose can differ by a few
    # ulps between libm implementations. Each producer checks bitwise equality.
    support_error = float(np.max(np.abs(x[frame.fixed] - frame.xyz[frame.fixed])))
    if not np.array_equal(mask, frame.fixed) or support_error > 1e-11:
        raise ValueError("Support changed")
    size = sum(item["evaluations"] for item in report["passes"])
    if method != "direct":
        prep = report["descent"]
        indices, displacement = np.asarray(prep["accepted"]).T
        indices = indices.astype(np.int64)
        size += prep["evaluations"]
        if (
            len(indices) != descent.protocol()["steps"]
            or displacement.max() > 0.02000001
            or indices[-1] != prep["evaluations"] - 1
            or np.any(np.diff(indices) <= 0)
            or np.any(np.diff(trace[np.r_[0, indices], 0]) > 0)
        ):
            raise ValueError("Invalid damped approach")
    if size != len(trace) or not np.isfinite(trace).all():
        raise ValueError("Incomplete energy record")
    u, table = independent(sim, frame.parts(x))
    residual = segment.observe(frame, x, table[:, 5:])
    broken = lengths(frame, x)
    max_error = float(abs(table[:, 5:] - f).max())
    difference = float(abs(u - report["after"]["potential_ev"]))
    usable = residual["force_norm_ev_a"] <= recipe["target_ev_a"] and not broken
    if (
        not np.array_equal(table[:, 0], np.arange(1, len(f) + 1))
        or not np.allclose(x, table[:, 2:5], rtol=0, atol=1e-9)
        or difference > 1e-5
        or max_error > 1e-5
        or len(broken) != report["after"]["over_cutoff"]
        or bool(usable) != report["converged"]
    ):
        raise ValueError(
            f"Replay failed {folder} with energy and force errors {difference}, {max_error}"
        )
    return dict(
        host=host,
        start_ps=start,
        preparation=method,
        separation={**separation, "final": interface.distances(frame, x, pairs)},
        sha256=digest(src),
        source=recipe["source"],
        library=recipe["library"],
        eligible=bool(usable),
        evaluations=size,
        clamped=int(mask.sum()),
        maximum_support_error_angstrom=support_error,
        atoms=len(x),
        potential_ev=float(u),
        energy_error_ev=difference,
        maximum_force_error_ev_a=max_error,
        **residual,
        changes=broken,
    )


def main(args):
    sim = Simulator.local()
    cfg = json.loads(args.config.read_bytes())
    groups = {}
    for pair in cfg["pairs"]:
        results = []
        for host, start, dirname in ATTEMPTS:
            row = audit(
                sim,
                args.source / pair,
                args.runs / dirname / pair,
                host,
                start,
                {"impact-staged": "damped", "impact-open": "opened"}.get(dirname, "direct"),
            )
            print(
                pair,
                host,
                start,
                row["preparation"],
                row["eligible"],
                row["maximum_force_error_ev_a"],
                flush=True,
            )
            results.append(row)
        a, b, c = results[1], results[3], results[4]
        groups[pair] = dict(
            attempts=results,
            damped_minus_direct_ev=c["potential_ev"] - a["potential_ev"],
            opened_minus_damped_ev=results[5]["potential_ev"] - c["potential_ev"],
            across_hosts_same_changes=[x["source"] for x in a["changes"]]
            == [x["source"] for x in b["changes"]],
        )
    atomic_json(
        args.report,
        dict(
            config=digest(args.config),
            replay_executable=digest(sim.binary),
            source_index="zero based S8 followed by S16. New caps use -1.",
            damped=descent.protocol(),
            opened=interface.parameters(),
            groups=groups,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--source", type=Path, default=Path("artifacts/examples/tooth"))
    p.add_argument("--config", type=Path, default=Path("configs/segment-search.json"))
    p.add_argument("--report", type=Path, default=Path("reports/impact.json"))
    main(p.parse_args())
