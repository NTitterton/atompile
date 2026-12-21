"""A portable training edition of the measured mechanical design tasks in AtomPile."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import curriculum, release, workspace
from .fetch import atomic_json, digest
from .resources import CARDS

PLACEMENTS = ("bearing", "gear", "drive")
SPLITS = ("train", "play", "validation", "test")
DIAGNOSTICS = (
    "interface_forces",
    "interface_scans",
    "contact_steps",
    "contacts_local",
    "contacts_file",
)
PROMPTS = "machine_prompts"
TEXT = pa.string()
SCHEMA = pa.schema(
    dict(
        id=TEXT,
        split=TEXT,
        task=TEXT,
        group=TEXT,
        request_id=TEXT,
        prompt=TEXT,
        legal_codes=pa.list_(pa.list_(TEXT)),
        target=pa.list_(TEXT),
    )
)


def inputs():
    """Copy only explicitly listed components. Never follow paths supplied by the card."""
    files = set(workspace.mapping((*PLACEMENTS, "assembly"), workspace.SPLITS))
    files.update(
        {
            "environment/drive.json.gz",
            "environment/drive.json.gz.receipt.json",
            "provenance/assembly.json",
            "data/assembly_parts/reference/assembly_parts-reference.parquet",
            "provenance/interface-checks.json",
            "provenance/mobile-search.json",
            "provenance/mobile-opened.json",
            "provenance/steps/questions.json",
        }
    )
    files.update(f"data/assembly_prompts/{s}/assembly_prompts-{s}.parquet" for s in SPLITS)
    files.update(f"data/{name}/diagnostic/{name}.parquet" for name in DIAGNOSTICS)
    files.update(
        f"provenance/steps/h{atom}-2-{state}.json"
        for atom in (15558, 15703)
        for state in ("damped", "opened")
    )
    return sorted(files)


def encode(example, split, assembly=None):
    """Keep exact prompt bytes and ordered menus. Only training rows carry answers."""
    if split not in SPLITS or example.split != ("train" if split == "play" else split):
        raise ValueError("Wrong source partition")
    task = example.task
    if assembly is None:
        if task not in PLACEMENTS:
            raise ValueError("Unknown placement")
        codes = [list(example.actions)]
        target = [example.answer] if split == "train" else None
        request_id = example.id
    else:
        from nanollm.gears.tournament import fingerprint
        from nanollm.synthesis.space import program_codes

        info = json.loads(example.details)
        spec = info["request"]
        request_id = fingerprint(spec)
        codes = assembly["legal_codes"]
        target = assembly["target"]
        program = info["program"]
        if (
            task != "assembly_context"
            or info["role"] != ("supervision" if split == "train" else split)
            or example.group != "assembly/" + spec["window"]["pair"]
            or assembly["pair"] != spec["window"]["pair"]
            or assembly["request_id"] != request_id
            or assembly["split"] != split
            or assembly["prompt"] != example.prompt
            or len(codes) != 5
            or tuple(a for group in codes for a in group) != example.actions
            or any(not a.startswith(str(i)) for i, group in enumerate(codes) for a in group)
            or (split == "train") != (program is not None)
            or target != (program_codes(program) if program is not None else None)
        ):
            raise ValueError("Mismatch between assembly context and target")
        task = "assembly"
    if (
        any(not group or len(set(group)) != len(group) for group in codes)
        or any(not (len(a) == 3 and a.isascii() and a.isdecimal()) for a in example.actions)
        or target is not None
        and (
            len(codes) != len(target)
            or any(t not in group for t, group in zip(target, codes, strict=True))
        )
    ):
        raise ValueError("Invalid response menu or label")
    return dict(
        id=example.id,
        split=split,
        task=task,
        group=example.group,
        request_id=request_id,
        prompt=example.prompt,
        legal_codes=codes,
        target=target,
    )


def instructions(root, split):
    """Reconstruct and check the joins between ordinary tables and exact training inputs."""
    metadata = root / "provenance"
    for task in PLACEMENTS:
        src = root / "data" / "design" / split / f"{task}.parquet"
        meta = json.loads((metadata / "briefs" / f"{task}-{split}.json").read_bytes())
        if (
            meta["task"] != task
            or meta["sha256"] != digest(src)
            or meta["role"] != split
            or meta["count"] != pq.ParquetFile(src).metadata.num_rows
        ):
            raise ValueError("Different original placement prompts")
        for ex in curriculum.examples([src]):
            if ex.task != task:
                raise ValueError("Unexpected placement task")
            yield encode(ex, split)
    role = "supervision" if split == "train" else split
    context = metadata / "assembly-inputs" / (role + ".parquet")
    receipt = json.loads(context.with_suffix(".json").read_bytes())
    named = root / "data" / "assembly_prompts" / split / f"assembly_prompts-{split}.parquet"
    index = json.loads((metadata / "assembly.json").read_bytes())
    if (
        receipt != index["questions"][role]
        or digest(context) != receipt["sha256"]
        or digest(named) != index["files"][named.name]["sha256"]
        or receipt["count"] != pq.ParquetFile(named).metadata.num_rows
    ):
        raise ValueError("Different assembly prompts")
    rows = pq.ParquetFile(named).read().to_pylist()
    for ex, row in zip(curriculum.examples([context]), rows, strict=True):
        yield encode(ex, split, row)


def audit(rows, split, seen, families):
    """Shaft and mesh separation applies to placement. Assembly holds out operating windows."""
    counts = Counter()
    for row in rows:
        if row["id"] in seen or (row["target"] is None) != (split != "train"):
            raise ValueError("Repeated prompt or leaked label")
        seen.add(row["id"])
        counts[row["task"]] += 1
        if row["task"] in PLACEMENTS:
            partition = "train" if split == "play" else split
            if families.setdefault(row["group"], partition) != partition:
                raise ValueError("Placement geometry crossed partitions")
    if set(counts) != {*PLACEMENTS, "assembly"}:
        raise ValueError("Missing task")
    return dict(counts)


def add_prompts(package, scratch):
    seen, families, totals = set(), {}, {}
    for split in SPLITS:
        rows = list(instructions(package.path, split))
        totals[split] = audit(rows, split, seen, families)
        file = scratch / (split + ".parquet")
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), file, compression="zstd")
        if pq.ParquetFile(file).read().to_pylist() != rows:
            raise ValueError("Changed training examples during export")
        package.table(PROMPTS, split, file, rows=len(rows))
    return totals


def copy_inputs(source, package, inventory):
    for key in inputs():
        relative = Path(key)
        entry = inventory[key]
        path = source / key
        if path.stat().st_size != entry["bytes"] or path.resolve() != source.resolve() / key:
            raise ValueError(f"Unexpected size or redirected file in {key}")
        if relative.parts[0] == "data":
            _, name, split, leaf = relative.parts
            if (name, split) != (entry["config"], entry["split"]) or entry["rows"] < 1:
                raise ValueError(f"Invalid source table {key}")
            package.table(name, split, path, key=leaf, rows=entry["rows"], sha256=entry["sha256"])
        else:
            package.add(path, key, sha256=entry["sha256"])
        if package.files[key] != entry:
            raise ValueError(f"Different original file {key}")


def build(source, dest, *, sha256=None, card=CARDS / "machines.md"):
    """Independently copy the study from a full snapshot, leaving the parent untouched."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("Keep the new edition outside its parent dataset")
    parent = source / "manifest.json"
    signature = digest(parent)
    if sha256 is not None and signature != sha256:
        raise ValueError("Different parent manifest")
    data = json.loads(parent.read_bytes())
    files = data["files"]
    if set(inputs()).difference(files):
        raise ValueError(f"Missing machine input {min(set(inputs()).difference(files))}")
    size = sum(files[k]["bytes"] for k in inputs())
    dest.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(dest.parent).free < size + 1_000_000_000:
        raise ValueError("Insufficient space for an independent copy")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".machines-") as scratch:
        path = Path(scratch)
        package = release.Package(path / "machines", link_large=False)
        copy_inputs(source, package, files)
        counts = add_prompts(package, path)
        recipe = dict(version="machines-v1", parent=signature, inputs=inputs(), tasks=counts)
        atomic_json(path / "edition.json", recipe)
        package.add(path / "edition.json", "provenance/edition.json")
        manifest = package.finish(card, "AtomPile Machines", PROMPTS, {"PARENT": signature})
        measured = sum(x["bytes"] for x in manifest["files"].values())
        report = dict(
            sha256=digest(package.path / "manifest.json"),
            parent=signature,
            files=len(manifest["files"]),
            bytes=measured
            + sum((package.path / s).stat().st_size for s in ("README.md", "manifest.json")),
            tasks=counts,
            counts=manifest["counts"],
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        package.path.rename(dest)
    return report
