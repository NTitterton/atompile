"""Recheck every selected coordinate key through the training reader with bounded memory."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

from atompile.fetch import atomic_json, digest
from atompile.index import batch_keys, hex_column, load
from atompile.records import lens
from atompile.stream import frame_batches


def scan(root, split, sha, source=None):
    counts = Counter()
    sources = Counter()
    milestone = 1_000_000
    for b in frame_batches(root, split=split, sha256=sha, source=source, batch_size=4096):
        keys, groups, splits, _ = batch_keys(b)
        names = b["source"]
        if (
            not hex_column(keys).equals(b["geometry_sha256"])
            or groups != b["group"].to_pylist()
            or splits != b["composition_split"].to_pylist()
            or (split != "audit" and (set(splits) != {split} or pc.any(b["in_audit"]).as_py()))
            or not pc.all(pc.equal(names, names[0])).as_py()
        ):
            raise ValueError("Wrong coordinate key, composition split or source")
        present = lens(b["forces_ev_a"]) > 0
        if not np.array_equal(
            present, pc.is_valid(b["force_origin"]).to_numpy(zero_copy_only=False)
        ):
            raise ValueError("Missing provenance for a force field")
        sources[names[0].as_py()] += len(b)
        counts.update(
            frames=len(b),
            atoms=pc.sum(b["n_atoms"]).as_py(),
            distinct=pc.sum(b["first"]).as_py(),
            first_within_source=pc.sum(b["first_within_source"]).as_py(),
            forces=int(present.sum()),
            reference=pc.sum(pc.equal(b["force_origin"], "ani_reference")).as_py() or 0,
            changed=pc.sum(b["force_discrepancy"]).as_py() or 0,
        )
        if counts["frames"] >= milestone:
            print(split, counts["frames"], "frames checked", flush=True)
            milestone += 1_000_000
    if not counts:
        raise ValueError("No matching frames")
    print(split, dict(counts), flush=True)
    return dict(totals=dict(counts), sources=dict(sources))


def main(args):
    root = args.snapshot
    sha = digest(root / "manifest.json")
    if args.sha256 and sha != args.sha256:
        raise ValueError("Unexpected snapshot manifest")
    records = {k: scan(root, k, sha, args.source) for k in args.splits}
    totals = sum((Counter(r["totals"]) for r in records.values()), Counter())
    if args.source is None:
        src = root / "provenance/geometry_index.json"
        if load(root / "manifest.json")["files"]["provenance/geometry_index.json"][
            "sha256"
        ] != digest(src):
            raise ValueError("Unverified geometry totals")
        idx = load(src)
        for key, r in records.items():
            if (
                key != "audit"
                and r["totals"]["distinct"] != idx["splits"]["unique_without_audit"][key]
            ):
                raise ValueError("Different number of distinct geometries in a composition split")
        if len(records) == 4 and (
            totals["distinct"] != idx["totals"]["distinct"]
            or idx["totals"]["shared_with_audit"] == 0
            and totals["frames"] != idx["totals"]["frames"]
        ):
            raise ValueError("Geometry accounting mismatch")
    atomic_json(
        args.report, dict(snapshot=sha, source=args.source, totals=dict(totals), splits=records)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    names = ("train", "validation", "test", "audit")
    p.add_argument("--splits", nargs="+", choices=names, default=names)
    p.add_argument("--sha256")
    p.add_argument("--source")
    p.add_argument("--report", type=Path, required=True)
    main(p.parse_args())
