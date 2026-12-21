"""Check every flagged identifier against the original published tables."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from atompile.fetch import atomic_json, digest
from atompile.proximity import GEOMETRY, PairReview
from atompile.snapshot import Snapshot


def check(data, folder):
    review = PairReview(data, folder)
    result = {}
    for config, key in review.tables.items():
        if config == "frames":
            continue
        field = GEOMETRY if key == GEOMETRY else "id"
        summary = {}
        blocks = Counter()
        for role, total in data.counts[config].items():
            seen = excluded = 0
            cols = [field, "block"] if config == "matched_keys" else [field]
            for b in data.batches(config, role, columns=cols, batch_size=16384):
                selected = review.flags(b, config)
                left = review.exclude(b, config)
                n = pc.sum(selected).as_py()
                if len(left) + n != len(b) or pc.any(review.flags(left, config)).as_py():
                    raise ValueError("Filter is not idempotent")
                if config == "matched_keys":
                    for key_, flag in zip(
                        b["block"].to_pylist(), selected.to_pylist(), strict=True
                    ):
                        blocks[key_, flag] += 1
                seen += len(b)
                excluded += n
            if seen != total:
                raise ValueError("Incomplete partition")
            summary[role] = dict(input=seen, excluded=excluded, retained=seen - excluded)
        if any(blocks[b, not state] for b, state in blocks):
            raise ValueError("Filtering split a matched block")
        result[config] = summary
    return result


def run(root, extra, folder):
    snap = json.loads((folder / "snapshots.json").read_bytes())["snapshots"]
    d = json.loads((folder / "close-pairs.json").read_bytes())
    result = {}
    for key in ("atompile", "sft", "carbon", "matched"):
        if key == "matched":
            data = Snapshot(extra, sha256=d["matched"])
        else:
            data = Snapshot(root / key, sha256=snap[key]["sha256"])
        result[key] = check(data, folder)
    parent = result["atompile"]
    if sum(v["excluded"] for v in parent["geometry_index"].values()) != d["frames"]:
        raise ValueError("Frame index mismatch")
    for key in ("tasks_aligned", "science_examples", "force_local"):
        for role, rec in parent[key].items():
            if rec["excluded"] != d["questions"][key][role]["flagged"]:
                raise ValueError("Incomplete question exclusion")
    matched = result["matched"]
    if (
        matched["matched_keys"] != matched["matched_questions"]
        or matched["supervised"]["train"] != matched["matched_keys"]["train"]
        or parent["force_local"] != parent["force_frames"]
        or parent["tasks_aligned"]["train"] != result["sft"]["science"]["train"]
        or parent["force_local"]["train"] != result["sft"]["local_forces"]["train"]
    ):
        raise ValueError("Mismatched exclusions")
    return dict(input=digest(folder / "close-pairs.json"), tables=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1", type=Path, default=Path("artifacts/snapshots/v1"))
    p.add_argument("--matched", type=Path, default=Path("artifacts/experiments/matched"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports/close-audit.json"))
    a = p.parse_args()
    if any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.v1, a.matched)):
        p.error("Keep output separate")
    pa.set_cpu_count(1)
    res = run(a.v1, a.matched, a.reports)
    atomic_json(a.out, res)
    print(res["tables"]["carbon"])
    print(res["tables"]["matched"]["matched_keys"])
