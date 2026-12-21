"""Compare every carbon row to the full force stream, selecting from actual site numbers."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from check_release import verify_files

from atompile import carbon, stream
from atompile.fetch import atomic_json, digest


def stored(root, manifest, split):
    for key, info in sorted(manifest["files"].items()):
        if info.get("config") == carbon.NAME and info["split"] == split:
            with pq.ParquetFile(root / key) as file:
                if not file.schema_arrow.equals(carbon.SCHEMA):
                    raise ValueError("Incorrect output columns")
                yield from file.iter_batches(batch_size=4096, use_threads=False)


def compare(blocks, parent, signature, split):
    child = next(blocks, None)
    sources = defaultdict(Counter)
    groups = Counter()
    total = Counter()
    scanned = 0
    # On this path even non-carbon structures are read and checked for membership.
    for raw in stream.frame_batches(
        parent, split=split, sha256=signature, required=("forces",), batch_size=4096
    ):
        scanned += len(raw)
        which = carbon.mask(raw)
        if not which.any():
            continue
        expected = carbon.annotate(raw.filter(which), split)
        counts = carbon.totals(expected)
        total.update(counts)
        sources[expected["source"][0].as_py()].update(counts)
        groups.update(expected["group"].to_pylist())
        while len(expected):
            if child is None:
                raise ValueError(f"Missing frames in {split}")
            n = min(len(child), len(expected))
            if not child.slice(0, n).equals(expected.slice(0, n)):
                raise ValueError(f"Different observations or ordering in {split}")
            expected = expected.slice(n)
            child = next(blocks, None) if n == len(child) else child.slice(n)
    if child is not None:
        raise ValueError(f"Extra frames in {split}")
    return dict(scanned=scanned, totals=total, sources=sources, groups=groups)


def verify(root, parent, signature=None, parent_signature=None):
    files = verify_files(root, signature)
    if set(files["counts"]) != {carbon.NAME} or set(files["counts"][carbon.NAME]) != set(
        carbon.SPLITS
    ):
        raise ValueError("Missing or unexpected configurations")
    name = "provenance/edition.json"
    if name not in files["files"]:
        raise ValueError("Missing edition receipt")
    record = json.loads((root / name).read_bytes())
    sha = digest(parent / "manifest.json")
    if (
        record["version"] != carbon.VERSION
        or record["parent"] != sha
        or (parent_signature and sha != parent_signature)
    ):
        raise ValueError("Wrong parent or edition")
    for notice in carbon.NOTICES:
        key = "provenance/" + notice
        if (
            record["notices"][key] != files["files"][key]["sha256"]
            or digest(parent / key) != record["notices"][key]
        ):
            raise ValueError("Different parent notice")
    has_order = "md22_sequence" in json.loads((parent / "manifest.json").read_bytes())["counts"]
    if has_order != (carbon.MD22_OUTPUT in files["files"]):
        raise ValueError("Missing or unexpected MD22 frame order")
    if has_order and not (
        record["notices"][carbon.MD22_INPUT]
        == files["files"][carbon.MD22_OUTPUT]["sha256"]
        == digest(parent / carbon.MD22_INPUT)
    ):
        raise ValueError("Different MD22 frame order")
    seen = set()
    splits = {}
    for split in carbon.SPLITS:
        stats = compare(stored(root, files, split), parent, sha, split)
        if (
            stats["totals"] != record["splits"][split]
            or dict(stats["sources"]) != record["sources"][split]
            or stats["groups"] != record["groups"][split]
            or stats["totals"]["frames"] != files["counts"][carbon.NAME][split]
        ):
            raise ValueError(f"Source, group or score summary differs in {split}")
        if split != "audit":
            if seen.intersection(stats["groups"]):
                raise ValueError("Composition split leakage")
            seen.update(stats["groups"])
        splits[split] = dict(
            checked=stats["scanned"],
            retained=stats["totals"]["frames"],
            sites=stats["totals"]["atoms"],
            groups=len(stats["groups"]),
            sources=len(stats["sources"]),
        )
        print(split, splits[split], flush=True)
    return dict(
        sha256=digest(root / "manifest.json"),
        parent=sha,
        splits=splits,
        checked=sum(s["checked"] for s in splits.values()),
        retained=sum(s["retained"] for s in splits.values()),
        sites=sum(s["sites"] for s in splits.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--sha256")
    p.add_argument("--parent-sha256")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report and any(
        a.report.resolve().is_relative_to(folder.resolve()) for folder in (a.snapshot, a.parent)
    ):
        p.error("Choose a report outside both datasets")
    info = verify(a.snapshot, a.parent, a.sha256, a.parent_sha256)
    if a.report:
        atomic_json(a.report, info)
    print(info["retained"], "of", info["checked"], "frames with forces")
