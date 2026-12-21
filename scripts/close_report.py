"""Trace very short separations through AtomPile, model inputs and the matched blocks."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import close_pairs
import element_pairs
import pyarrow as pa
import pyarrow.compute as pc

from atompile.fetch import atomic_json, digest
from atompile.records import SYMBOLS
from atompile.snapshot import Snapshot

PAIRS = "close-pairs.csv.gz"
QUESTIONS = "close-questions.csv.gz"
SUMMARY = "close-pairs.json"


def read(path):
    return json.loads(path.read_bytes())


def save(folder, filename, rows):
    buffer = io.StringIO()
    out = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    path = folder / filename
    with (
        path.open("wb") as fd,
        gzip.GzipFile(fileobj=fd, filename="", mtime=0, mode="wb") as zipfile,
    ):
        zipfile.write(buffer.getvalue().encode())
    return digest(path)


def load(src, folder, totals):
    spec = close_pairs.recipe(src)
    known = {r["lock_id"]: r for b in src.batches("inventory", "catalog") for r in b.to_pylist()}
    records = {}
    comparisons = Counter()
    coords = defaultdict(set)
    details = []
    for split in element_pairs.SPLITS:
        rows, counts = close_pairs.load(folder, split, spec)
        if (
            counts["scanned"] != totals["splits"][split]["totals"]["frames"]
            or counts.get("frames", 0) != len(rows)
            or counts.get("pairs", 0) != sum(len(r["pairs"]) for r in rows)
            or counts.get("first", 0) != sum(r["first"] for r in rows)
        ):
            raise ValueError("Unexpected scan totals")
        for r in rows:
            obj = known[r["lock_id"]]
            src_name = r["source"]
            key = src_name, obj["object"], r["source_row"]
            if (
                src_name != obj["source"]
                or split != r["split"]
                or key in records
                or not 0 <= r["frame_row"] < obj["frames"]
                or not r["pairs"]
                or r["has_forces"] != (r["max_force_ev_a"] is not None)
            ):
                raise ValueError("Bad source identity or label")
            r["object"] = obj["object"]
            records[key] = r
            coords[r["geometry_sha256"]].add(split)
            eligible = set()
            for q in r["pairs"]:
                i, j = q["i"], q["j"]
                m = q["image"]
                if not (
                    len(m) == 3
                    and all(type(x) is int for x in m)
                    and 0 <= i <= j < r["n_atoms"]
                    and (i != j or any(m))
                    and 0 <= q["angstrom"] <= 0.5
                ):
                    raise ValueError("Invalid pair")
                eligible.add(tuple(sorted([q["a"], q["b"]], key=SYMBOLS.index)))
                fields = (
                    "split",
                    "source",
                    "object",
                    "lock_id",
                    "source_row",
                    "frame_row",
                    "geometry_sha256",
                    "n_atoms",
                    "method",
                    "has_forces",
                    "max_force_ev_a",
                    "first",
                )
                details.append(
                    dict(
                        **{f: r[f] for f in fields},
                        i=i,
                        j=j,
                        a=q["a"],
                        b=q["b"],
                        shift_x=m[0],
                        shift_y=m[1],
                        shift_z=m[2],
                        angstrom=q["angstrom"],
                    )
                )
            for a, b in eligible:
                comparisons[split, src_name, a, b] += 1
    if any(len(v) > 1 for v in coords.values()) or len(coords) != sum(
        r["first"] for r in records.values()
    ):
        raise ValueError("Lost or leaking coordinate groups")
    return records, details, comparisons


def close(ids, snapshot, config, split, records):
    keys = set()
    matched = config == "matched_keys"
    source = "source_row" if matched else "source_rows"
    cols = ["id", "task", "source", "object", source]
    if matched:
        cols.append("block")
    for b in snapshot.batches(config, split, columns=cols, batch_size=4096):
        items = pc.is_in(b["source"], value_set=ids)
        if not pc.any(items).as_py():
            continue
        for q in b.filter(items).to_pylist():
            refs = [q[source]] if matched else q[source]
            found = []
            for i in refs:
                key = q["source"], q["object"], i
                if key in records:
                    r = records[key]
                    expected = split if split != "play" else "train"
                    if expected != r["split"]:
                        raise ValueError("Question references different geometry split")
                    found.append(r)
            if found:
                if q["id"] in keys:
                    raise ValueError("Repeated prompt")
                keys.add(q["id"])
                yield dict(
                    config=config,
                    split=split,
                    id=q["id"],
                    source=q["source"],
                    task=q["task"],
                    block=q.get("block", ""),
                    geometry=" ".join(r["geometry_sha256"] for r in found),
                    nearest_angstrom=min(p["angstrom"] for r in found for p in r["pairs"]),
                )


def verify_sft(snapshot, rows):
    result = {}
    for config, parent in [("science", "tasks_aligned"), ("local_forces", "force_local")]:
        keys = {r["id"] for r in rows if r["config"] == parent and r["split"] == "train"}
        seen = Counter()
        ids = pa.array(sorted(keys), type=pa.string())
        for b in snapshot.batches(config, "train", columns=["id"], batch_size=32768):
            seen.update(b["id"].filter(pc.is_in(b["id"], value_set=ids)).to_pylist())
        if seen != Counter(keys):
            raise ValueError("SFT question IDs differ")
        result[config] = dict(
            flagged=len(keys), retained=snapshot.counts[config]["train"] - len(keys)
        )
    return result


def summarize_questions(data, matched, sft, records, reports):
    focus = pa.array(sorted({k[0] for k in records}))
    rows = []
    counts = {}
    by_fitting = defaultdict(set)
    matched_groups = {}
    blocks = []
    visible = {q["id"]: q for q in read(reports / "prompt-pairs.json")["closest"]}
    confirmed = set()
    for config in ["science_examples", "force_local", "matched_keys", "tasks_aligned"]:
        snapshot = matched if config == "matched_keys" else data
        counts[config] = {}
        for role in sorted(snapshot.counts[config]):
            group = list(close(focus, snapshot, config, role, records))
            stats = dict(
                flagged=len(group),
                questions=snapshot.counts[config][role],
                tasks=dict(Counter(q["task"] for q in group)),
            )
            if config == "matched_keys":
                blocked = {r["block"] for r in group}
                hits = {q["id"] for q in group}
                affected = [
                    dict(split=role, id=r["id"], block=r["block"], direct=int(r["id"] in hits))
                    for b in matched.batches(config, role, columns=["id", "block"])
                    for r in b.to_pylist()
                    if r["block"] in blocked
                ]
                if sum(r["direct"] for r in affected) != len(hits):
                    raise ValueError("Could not recover all matched decisions")
                matched_groups[role] = dict(blocks=len(blocked), questions=len(affected))
                blocks.extend(affected)
            if config in ("force_local", "science_examples"):
                for q in group:
                    by_fitting["fit" if role in ("train", "play") else role].update(
                        q["geometry"].split()
                    )
                    if q["id"] in visible:
                        confirmed.add(q["id"])
            counts[config][role] = stats
            rows.extend(group)
    if set(visible) != confirmed:
        raise ValueError("Check the effect of prompt rounding near 0.5 angstrom")
    for q in rows:
        q["visible_in_v1_input"] = (
            int(q["id"] in visible) if q["config"] in ("force_local", "science_examples") else ""
        )
    return (
        rows,
        blocks,
        dict(
            questions=counts,
            sft=verify_sft(sft, rows),
            matched_groups=matched_groups,
            selected_geometries={k: len(v) for k, v in by_fitting.items()},
            visible_inputs=len(confirmed),
        ),
    )


def run(a):
    snap = read(a.reports / "snapshots.json")["snapshots"]
    src = Snapshot(a.v1 / "atompile", sha256=snap["atompile"]["sha256"])
    sft = Snapshot(a.v1 / "sft", sha256=snap["sft"]["sha256"])
    matched = Snapshot(a.matched, sha256=read(a.reports / "matched.json")["sha256"])
    data, details, bins = load(src, a.runs, read(a.reports / "frame-stream.json"))
    questions, blocks, stats = summarize_questions(src, matched, sft, data, a.reports)
    physical = {}
    sources = {}
    for label, collection in [("split", physical), ("source", sources)]:
        for val in sorted({r[label] for r in data.values()}):
            chosen = [r for r in data.values() if r[label] == val]
            collection[val] = dict(
                frames=len(chosen),
                pairs=sum(len(r["pairs"]) for r in chosen),
                distinct=len({r["geometry_sha256"] for r in chosen}),
                forces=sum(r["has_forces"] for r in chosen),
                minimum=min(t["angstrom"] for r in chosen for t in r["pairs"]),
            )
    a.out.mkdir(exist_ok=True, parents=True)
    hashes = {
        PAIRS: save(a.out, PAIRS, details),
        QUESTIONS: save(a.out, QUESTIONS, questions),
        "close-blocks.csv.gz": save(a.out, "close-blocks.csv.gz", blocks),
    }
    body = dict(
        parent=src.sha256,
        matched=matched.sha256,
        sft_sha256=sft.sha256,
        carbon_sha256=snap["carbon"]["sha256"],
        files=hashes,
        cutoff_angstrom=0.5,
        frames=len(data),
        geometries=sum(r["first"] for r in data.values()),
        by_split=physical,
        by_source=sources,
        site_pairs=len(details),
        element_pair_frames=sum(bins.values()),
        **stats,
    )
    atomic_json(a.out / SUMMARY, body)
    print(physical)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1", type=Path, default=Path("artifacts/snapshots/v1"))
    p.add_argument("--matched", type=Path, default=Path("artifacts/experiments/matched"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--runs", type=Path, default=Path("runs/close-pairs"))
    args = p.parse_args()
    if any(
        args.out.resolve().is_relative_to(r.resolve()) for r in (args.v1, args.matched, args.runs)
    ):
        p.error("Keep output separate from inputs")
    pa.set_cpu_count(1)
    run(args)
