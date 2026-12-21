"""Classify differences *after* aligning ANI-2x by position. Never repair from this diagnostic."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from atompile import ani_reference as reference
from atompile import index, quality, records
from atompile.fetch import atomic_json, digest


def classify(z, raw, aligned, native):
    """Distinguish a vector permutation from different underlying magnitudes."""
    native = np.asarray(native)
    if not np.array_equal(np.sort(native), np.arange(len(z))):
        raise ValueError("Invalid permutation")
    proof = quality.compare(z, raw, aligned)
    if proof["identity_max_ev_a"] <= quality.MATCH_EV_A:
        raise ValueError("Included an unchanged frame")
    err = np.linalg.norm(raw[native] - aligned, axis=1).max()
    return {
        **proof,
        "native_sequence": bool(err <= quality.MATCH_EV_A),
        "native_max_ev_a": float(err),
        "native_order_changed": bool(np.any(native != np.arange(len(z)))),
        "native_cross_species": bool(np.any(z[native] != z)),
    }


def audit(root):
    ref = root / "ani-reference"
    info = index.load(ref / "manifest.json")
    reference.validate(info, root / "quality" / "manifest.json")
    if reference.MAX_FORCE_DIFFERENCE != quality.MATCH_EV_A:
        raise ValueError("Different force thresholds")
    groups = defaultdict(Counter)
    overall = Counter()
    extreme = {}
    worst = native_worst = 0.0
    for j, (name, record) in enumerate(info["files"].items(), 1):
        parent = root / "frames" / "ani2x" / name
        if digest(parent) != record["frame_sha256"] or digest(ref / name) != record["sha256"]:
            raise ValueError("Changed source")
        f = pq.ParquetFile(parent)
        g = pq.ParquetFile(ref / name)
        if not f.schema_arrow.equals(records.SCHEMA) or not g.schema_arrow.equals(reference.SCHEMA):
            raise ValueError("Wrong table")
        rows = 0
        for b, c in zip(
            f.iter_batches(
                4096, columns=["source_row", "atomic_numbers", "forces_ev_a"], use_threads=False
            ),
            g.iter_batches(4096, use_threads=False),
            strict=True,
        ):
            if not (
                b["source_row"].equals(c["source_row"])
                and np.array_equal(c["frame_row"].to_numpy(), rows + np.arange(len(b)))
                and set(c["lock_id"].unique().to_pylist()) == {record["lock_id"]}
            ):
                raise ValueError("ANI index mismatch")
            rows += len(b)
            overall["frames"] += len(b)
            b, c = b.filter(c["different"]), c.filter(c["different"])
            x = b["atomic_numbers"].flatten().to_numpy()
            a = b["forces_ev_a"].flatten().flatten().to_numpy().reshape(-1, 3).astype(float)
            t = c["forces_ev_a"].flatten().flatten().to_numpy().reshape(-1, 3).astype(float)
            idx = c["native_indices"].flatten().to_numpy()
            ends = np.cumsum(c["n_atoms"].to_numpy())
            if not len(x) == len(a) == len(t) == len(idx) == (ends[-1] if len(ends) else 0):
                raise ValueError("Mismatched atom lists")
            start = 0
            for k, stop in enumerate(ends):
                s = slice(start, stop)
                proof = classify(x[s], a[s], t[s], idx[s])
                counts = dict(
                    different=1,
                    sites=int(stop - start),
                    permutation=int(proof["requires_permutation"]),
                    assignment_changes_element=int(bool(proof["between_elements"])),
                    moved=proof["moved"],
                    cross_element_moves=proof["between_elements"],
                    identical_to_native_sequence=int(proof["native_sequence"]),
                    reordered_geometry=int(proof["native_order_changed"]),
                    reordered_between_species=int(proof["native_cross_species"]),
                )
                groups[int(stop - start)].update(counts)
                overall.update(counts)
                worst = max(worst, proof["assigned_max_ev_a"])
                native_worst = max(native_worst, proof["native_max_ev_a"])
                if proof["identity_max_ev_a"] > extreme.get("identity_max_ev_a", 0):
                    extreme = dict(
                        **proof,
                        lock_id=record["lock_id"],
                        object=record["object"],
                        **{
                            field: c[field][k].as_py()
                            for field in ("source_row", "frame_row", "reference_row", "n_atoms")
                        },
                    )
                start = stop
        if rows != record["rows"]:
            raise ValueError("Missing source rows")
        if j % 25 == 0:
            print("Checked", j, "files", overall["different"], "changed frames", flush=True)
    if (
        overall["frames"] != info["summary"]["rows"]
        or overall["different"] != info["summary"]["different"]
    ):
        raise ValueError("Incomplete ANI order audit")
    return dict(
        procedure=digest(Path(__file__)),
        reference=digest(ref / "manifest.json"),
        criterion="minimum total squared vector cost, then maximum distance in eV/angstrom",
        tolerance_ev_a=quality.MATCH_EV_A,
        counts=dict(overall),
        by_size={str(k): dict(v) for k, v in sorted(groups.items())},
        maximum_after_assignment_ev_a=worst,
        maximum_after_coordinate_alignment_ev_a=native_worst,
        largest_original_error=extreme,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("artifacts/atompile"))
    p.add_argument("--report", type=Path, default=Path("reports/ani-order.json"))
    args = p.parse_args()
    report = audit(args.root)
    atomic_json(args.report, report)
    print(report["counts"], report["maximum_after_assignment_ev_a"])
