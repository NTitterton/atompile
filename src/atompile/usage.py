"""Count the scientific inputs to each stage in units of questions, rows and geometries."""

from __future__ import annotations

import csv
import json
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import index
from .fetch import atomic_json, digest

VERSION = "scientific-inputs-v1"
SPLITS = ("train", "validation", "test")
ROLES = ("train", "play", "validation", "test")
STAGES = ("trial", "continuation", "force")
Q = ("source", "object", "source_rows", "id", "group", "task", "split")


@dataclass(frozen=True)
class Example:
    stage: str
    role: str
    source: str
    task: str
    group: str
    question: str
    # Content digest, atom count and source row address for each referenced structure.
    structures: tuple


def measure(batch):
    """Reuse the published coordinate equivalence, ignoring energies and other labels."""
    data = pa.RecordBatch.from_struct_array(batch)
    hashes, groups, splits, _ = index.batch_keys(data)
    for k, group, split, addr in zip(
        hashes,
        groups,
        splits,
        data.select(["source", "object", "source_row", "n_atoms"]).to_pylist(),
        strict=True,
    ):
        row = (addr["source"], addr["object"], addr["source_row"])
        yield group, split, (k.tobytes(), addr["n_atoms"], row)


def example(q, stage, role, frames):
    part = "train" if role == "play" else role
    if (
        not q["source_rows"]
        or stage not in STAGES
        or role not in ROLES
        or q["split"] != part
        or any(g != q["group"] or s != part for g, s, _ in frames)
        or [row for _, _, (_, _, row) in frames]
        != [(q["source"], q["object"], i) for i in q["source_rows"]]
    ):
        raise ValueError("Science question, composition split or frame address changed")
    return Example(
        stage, role, q["source"], q["task"], q["group"], q["id"], tuple(x[2] for x in frames)
    )


def science(path, split):
    """A comparison of energies can point to two different geometries."""
    with pq.ParquetFile(path) as f:
        for b in f.iter_batches(columns=[*Q, "stage", "frames"], batch_size=512, use_threads=False):
            counts = pc.list_value_length(b["frames"]).to_pylist()
            frames = list(measure(pc.list_flatten(b["frames"])))
            start = 0
            for q, n in zip(b.select([*Q, "stage"]).to_pylist(), counts, strict=True):
                yield example(q, q["stage"], split, frames[start : start + n])
                start += n


def force(local, frames, role):
    """Count a paired local and Cartesian question once, using its local identifier."""
    with pq.ParquetFile(local) as f:
        prompts = f.read(columns=list(Q), use_threads=False).to_pylist()
    i = 0
    with pq.ParquetFile(frames) as f:
        for b in f.iter_batches(columns=["id", "frame"], batch_size=512, use_threads=False):
            for key, raw in zip(b["id"].to_pylist(), measure(b["frame"]), strict=True):
                if i >= len(prompts) or key != prompts[i]["id"]:
                    raise ValueError("Force evidence does not match the local question")
                yield example(prompts[i], "force", role, [raw])
                i += 1
    if i != len(prompts):
        raise ValueError("Incomplete force evidence")


def counts(items):
    rows = {}
    coordinates = {}
    for ex in items:
        for key, n, address in ex.structures:
            if (
                rows.setdefault(address, (key, n)) != (key, n)
                or coordinates.setdefault(key, n) != n
            ):
                raise ValueError("Inconsistent measurements at one address")
    return dict(
        questions=len(items),
        sources=len({e.source for e in items}),
        compositions=len({e.group for e in items}),
        tasks=dict(sorted(Counter(e.task for e in items).items())),
        frame_references=sum(len(e.structures) for e in items),
        source_rows=len(rows),
        sites_in_rows=sum(n for _, n in rows.values()),
        distinct_geometries=len(coordinates),
        sites_in_distinct_geometries=sum(coordinates.values()),
    )


def sets(items):
    return dict(
        questions={e.question for e in items},
        compositions={e.group for e in items},
        source_rows={a for e in items for _, _, a in e.structures},
        geometries={k for e in items for k, _, _ in e.structures},
    )


def overlap(groups):
    seen = {k: sets(ex) for k, ex in groups.items()}
    return {
        f"{a}_with_{b}": {k: len(v & seen[b][k]) for k, v in seen[a].items()}
        for a, b in combinations(seen, 2)
    }


def aliases(items):
    """Identify the questions whose geometry is stored at more than one address."""
    first = {}
    repeated = set()
    for ex in items:
        for key, _, address in ex.structures:
            if first.setdefault(key, address) != address:
                repeated.add(key)
    groups = defaultdict(list)
    for ex in items:
        for key, _, (source, obj, row) in ex.structures:
            if key in repeated:
                groups[key.hex()].append(
                    dict(
                        source=source,
                        object=obj,
                        source_row=row,
                        stage=ex.stage,
                        role=ex.role,
                        question=ex.question,
                    )
                )
    return {
        k: sorted(v, key=lambda r: (r["stage"], r["role"], r["question"], r["source_row"]))
        for k, v in sorted(groups.items())
    }


def summarize(items):
    samples = list(items)
    if not samples or len({e.question for e in samples}) != len(samples):
        raise ValueError("Empty or repeated science question")
    roles = {r: [e for e in samples if e.role == r] for r in ROLES}
    fitting = roles["train"] + roles["play"]
    stages = {s: [e for e in samples if e.stage == s] for s in STAGES}
    boundaries = overlap(dict(fitting=fitting, validation=roles["validation"], test=roles["test"]))
    if any(any(x.values()) for x in boundaries.values()):
        raise ValueError("A held-out science split overlaps another partition")
    phases = overlap(stages)
    if any(v["source_rows"] for k, v in phases.items() if k.endswith("_force")):
        raise ValueError("Local force study reused a placement source row")
    by_source = defaultdict(list)
    for e in samples:
        by_source[e.source].append(e)
    out = {}
    for src, examples in sorted(by_source.items()):
        used = [e for e in examples if e.role in ("train", "play")]
        totals = counts(used)
        out[src] = dict(
            **{
                stage + "_train": sum(e.role == "train" and e.stage == stage for e in examples)
                for stage in STAGES
            },
            force_play=sum(e.role == "play" for e in examples),
            validation=sum(e.role == "validation" for e in examples),
            test=sum(e.role == "test" for e in examples),
            fit_questions=len(used),
            fit_rows=totals["source_rows"],
            fit_geometries=totals["distinct_geometries"],
            fit_sites=totals["sites_in_distinct_geometries"],
        )
    return dict(
        version=VERSION,
        identity=index.VERSION,
        all_roles=counts(samples),
        fitting=counts(fitting),
        placement_fitting=counts([e for e in fitting if e.stage != "force"]),
        force_fitting=counts([e for e in fitting if e.stage == "force"]),
        roles={k: counts(v) for k, v in roles.items()},
        stages={
            k: {
                r: counts([e for e in ex if e.role == r])
                for r in ROLES
                if any(e.role == r for e in ex)
            }
            for k, ex in stages.items()
        },
        boundaries=boundaries,
        stage_overlap=phases,
        supervision_and_play=overlap(dict(train=roles["train"], play=roles["play"]))[
            "train_with_play"
        ],
        sources=out,
        coordinate_aliases=aliases(samples),
    )


def audit(root, files):
    """Work from staged tables alone. Record every table read in the report."""
    from .atlas import referenced

    receipt = {}

    def read(key):
        path = referenced(root, files, key)
        receipt[key] = files[key]["sha256"]
        return path

    def table(name, split):
        return read(f"data/{name}/{split}/{split}.parquet")

    samples = []
    for split in SPLITS:
        samples.extend(science(table("science_examples", split), split))
    for role in ROLES:
        samples.extend(force(table("force_local", role), table("force_frames", role), role))
    report = summarize(samples)
    report["fit_by_stage"] = overlap(
        dict(
            placement=[e for e in samples if e.role == "train" and e.stage != "force"],
            force_train=[e for e in samples if e.role == "train" and e.stage == "force"],
            force_play=[e for e in samples if e.role == "play"],
        )
    )
    roles = defaultdict(Counter)
    for key in sorted(files):
        if not key.startswith("data/tasks_aligned/"):
            continue
        split = key.split("/")[2]
        tablefile = read(key)
        with pq.ParquetFile(tablefile) as f:
            if f.metadata.num_rows != files[key]["rows"] or split not in SPLITS:
                raise ValueError("Misplaced aligned question shard")
            for chunk in f.iter_batches(columns=["source", "split"], use_threads=False):
                if chunk["split"].null_count or not pc.all(pc.equal(chunk["split"], split)).as_py():
                    raise ValueError("Inconsistent question partition")
                for x in pc.value_counts(chunk["source"]).to_pylist():
                    roles[split][x["values"]] += x["counts"]
    if set(roles) != set(SPLITS):
        raise ValueError("Incomplete aligned question pool")
    coverage = index.load(read("provenance/coverage.json"))
    catalog = index.load(read("provenance/catalog.json"))
    sources = {x["id"]: x for x in catalog}
    if not (set(report["sources"]) | set().union(*roles.values())) <= sources.keys() or len(
        sources
    ) != len(catalog):
        raise ValueError("Unexpected source or duplicate in catalog")
    columns = next(iter(report["sources"].values()))
    rows = []
    for name, item in sorted(sources.items()):
        stats = coverage["sources"][name]
        counts = report["sources"].get(name, dict.fromkeys(columns, 0))
        if counts["fit_rows"] > stats.get("frames", 0) or (
            item["role"] != "pool"
            and (any(counts.values()) or any(r[name] for r in roles.values()))
        ):
            raise ValueError("Science questions outside the source pool")
        rows.append(
            dict(
                source=name,
                family=item["family"],
                role=item["role"],
                verified_bytes=stats["verified_bytes"],
                frames=stats.get("frames", 0),
                **{"aligned_" + k: roles[k][name] for k in SPLITS},
                **counts,
                license=item["license"],
                revision=item["version"],
                origin=item["origin"],
                credit=item["credit"],
            )
        )
    for field in ("verified_bytes", "frames"):
        if sum(x[field] for x in rows) != coverage["totals"][field]:
            raise ValueError("Source inventory totals disagree")
    report["inputs"] = receipt
    report["aligned"] = {s: sum(roles[s].values()) for s in SPLITS}
    return report, rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def add_release(pkg):
    report, rows = audit(pkg.path, pkg.files)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "science-sources.csv"
        write_csv(out, rows)
        report["csv_sha256"] = digest(out)
        atomic_json(out.with_suffix(".json"), report)
        for f in (out, out.with_suffix(".json")):
            pkg.add(f, "provenance/" + f.name)


def verify(root, sha256=None):
    from .atlas import referenced

    manifest = root / "manifest.json"
    if sha256 and sha256 != digest(manifest):
        raise ValueError("Changed snapshot manifest")
    files = json.loads(manifest.read_bytes())["files"]
    report, rows = audit(root, files)
    archived = referenced(root, files, "provenance/science-sources.csv")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / archived.name
        write_csv(path, rows)
        if path.read_bytes() != archived.read_bytes():
            raise ValueError("Source table differs")
    report["csv_sha256"] = digest(archived)
    if report != index.load(referenced(root, files, "provenance/science-sources.json")):
        raise ValueError("Source report differs")
    return report
