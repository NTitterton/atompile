"""Select verified geometry records from a local AtomPile snapshot."""

from __future__ import annotations

import hashlib
import heapq
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import force_policy, index
from .fetch import atomic_json, digest
from .records import NUMBERS, SCHEMA, SYMBOLS

LABELS = ("energy", "forces", "charges", "stress")


def reduced(text):
    """Flat stoichiometry only. Match the global task grouping without expanding sites."""
    formula = re.findall("([A-Z][a-z]?)([1-9][0-9]*)?", text)
    if (
        not formula
        or len(text) > 512
        or "".join(a + n for a, n in formula) != text
        or any(a not in NUMBERS for a, _ in formula)
    ):
        raise ValueError("Expected element symbols with optional positive integer counts")
    counts = Counter()
    for a, n in formula:
        counts[NUMBERS[a]] += int(n or 1)
    d = math.gcd(*counts.values())
    return "composition/" + ",".join(f"{SYMBOLS[i]}{n // d}" for i, n in sorted(counts.items()))


def read(root, files, path, kind, split, *, schema=None):
    item = files.get(path)
    file = root / path
    if not item or item.get("config") != kind or item.get("split") != split:
        raise ValueError("Unlisted table")
    if (
        file.is_symlink()
        or root.resolve() not in file.resolve().parents
        or file.stat().st_size != item["bytes"]
        or digest(file) != item["sha256"]
    ):
        raise ValueError(f"Inconsistent table {path}")
    table = pq.ParquetFile(file)
    if schema is None:
        schema = index.SCHEMA if kind == "geometry_index" else SCHEMA
    if table.metadata.num_rows != item["rows"] or not table.schema_arrow.equals(schema):
        raise ValueError("Wrong table shape or schema")
    return table


def matches(root, files, split, source, composition, geometry, required, allow_suspect=False):
    role = "audit" if split == "audit" else "pool"
    conditions = {"has_" + name: True for name in required}
    if split != "audit":
        conditions.update(in_audit=False, composition_split=split)
    if source:
        conditions["source"] = source
    if composition:
        conditions["group"] = reduced(composition)
    if geometry:
        if not re.fullmatch(r"[0-9a-f]{64}", geometry):
            raise ValueError("Use a lowercase SHA-256 geometry digest")
        conditions["geometry_sha256"] = geometry
    n = 0
    for path in sorted(files):
        if not re.fullmatch(f"data/geometry_index/{role}/{role}-[0-9]{{4}}[.]parquet", path):
            continue
        n += 1
        reader = read(root, files, path, "geometry_index", role)
        for batch in reader.iter_batches(batch_size=32768, use_threads=False):
            mask = pa.repeat(True, len(batch))
            for k, v in conditions.items():
                mask = pc.and_(mask, pc.equal(batch[k], v))
            if "forces" in required and not allow_suspect:
                mask = pc.and_(
                    mask,
                    pc.invert(
                        pc.is_in(batch["source"], value_set=pa.array(force_policy.QUARANTINE))
                    ),
                )
            view = batch.filter(mask)
            if len(view):
                yield view
    if not n:
        raise ValueError(f"No geometry index for {role}")


def _groups(batches, per_source):
    for batch in batches:
        if not per_source:
            yield None, batch
            continue
        runs = pc.run_end_encode(batch["source"])
        start = 0
        for source, end in zip(runs.values.to_pylist(), runs.run_ends.to_pylist(), strict=True):
            yield source, batch.slice(start, end - start)
            start = end


def choose(batches, limit, keep_repeats, seed, *, per_source=False):
    """Preserve the original seeded priorities independently in each requested source."""
    buckets = {}
    total = 0
    for group, batch in _groups(batches, per_source):
        chosen, heap = buckets.setdefault(group, ({}, []))
        if seed is None and len(chosen) == limit:
            continue
        hashes = batch["geometry_sha256"].to_pylist()
        for i, sha in enumerate(hashes):
            key = sha
            if keep_repeats:
                key = f"{batch['lock_id'][i].as_py()}/{batch['frame_row'][i].as_py()}"
            if key in chosen:
                continue
            if seed is not None:
                rank = -int.from_bytes(hashlib.sha256(f"{seed}/{key}".encode()).digest(), "big")
                if len(chosen) == limit:
                    if (rank, key) <= heap[0]:
                        continue
                    _, removed = heapq.heappop(heap)
                    del chosen[removed]
                    total -= 1
                heapq.heappush(heap, (rank, key))
            total += 1
            if total > 10000:
                raise ValueError("Selection exceeds 10000 frames. Reduce --per-source.")
            chosen[key] = batch.slice(i, 1).to_pylist()[0]
            if seed is None and len(chosen) == limit:
                if not per_source:
                    return list(chosen.values())
                break
    return [entry for chosen, _ in buckets.values() for entry in chosen.values()]


def frame_key(row, role):
    name = row["source"]
    token = row["lock_id"]
    if (
        not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
        or not re.fullmatch(r"[0-9a-f]{64}", token)
        or row["frame_row"] < 0
    ):
        raise ValueError("Unknown frame locator")
    return f"data/frames/{role}/{name}-{token[:16]}.parquet"


def resolve(root, files, role, selected):
    """Read only needed row groups. Confirm the coordinates, boundary, and source pointer."""
    previous = None
    for row in selected:
        name = frame_key(row, role)
        if name != previous:
            table = read(root, files, name, "frames", role)
            previous = name
            group = -1
            past = 0
        i = row["frame_row"]
        if i >= table.metadata.num_rows:
            raise ValueError("Frame pointer exceeds file")
        if i >= past:
            while i >= past:
                group += 1
                first = past
                past += table.metadata.row_group(group).num_rows
            part = table.read_row_group(group, use_threads=False)
        if i < first:
            raise ValueError("Nonmonotone frame order")
        batch = part.slice(i - first, 1).to_batches()[0]
        keys, entries = index.source_batch(batch, row, i)
        if index.hex_column(keys)[0].as_py() != row["geometry_sha256"] or any(
            row[k] != entries[k][0].as_py() for k in index.BASE.names
        ):
            raise ValueError("Geometry or annotation differs from the index")
        yield batch


def replace_ani(original, ref, item):
    """Replace the vector field and its derived maximum only on an exact row match."""
    n = item["n_atoms"]
    if (
        item["source"] != "ani2x"
        or any(ref[k] != item[k] for k in ("lock_id", "source_row", "frame_row", "n_atoms"))
        or sorted(ref["native_indices"]) != list(range(n))
    ):
        raise ValueError("Mismatched original force locator")
    f = np.asarray(ref["forces_ev_a"], dtype=np.float32)
    if f.shape != (n, 3) or not np.isfinite(f).all():
        raise ValueError("Invalid original forces")
    row = original.to_pylist()[0]
    row.update(
        forces_ev_a=ref["forces_ev_a"], max_force_ev_a=float(np.linalg.norm(f, axis=1).max())
    )
    return pa.RecordBatch.from_pylist([row], schema=SCHEMA)


def with_reference(root, files, role, selected, batches, changed):
    from . import ani, ani_reference

    previous = None
    for i, (item, original) in enumerate(zip(selected, batches, strict=True)):
        if item["source"] != "ani2x":
            yield original
            continue
        name = frame_key(item, role).replace("data/frames/", "data/ani_reference/")
        if name != previous:
            table = read(root, files, name, ani_reference.CONFIG, role, schema=ani_reference.SCHEMA)
            previous = name
            group = -1
            past = 0
        row = item["frame_row"]
        if row >= table.metadata.num_rows:
            raise ValueError("Original force row outside table")
        if row >= past:
            while row >= past:
                group += 1
                first = past
                past += table.metadata.row_group(group).num_rows
            block = table.read_row_group(group, use_threads=False)
        ref = block.slice(row - first, 1).to_pylist()[0]
        changed.append(
            dict(
                index=i,
                doi=ani.PAPER.version,
                diagnostic_sha256=files[name]["sha256"],
                reference_row=ref["reference_row"],
                native_indices=ref["native_indices"],
                different=ref["different"],
                max_error_ev_a=ref["max_error_ev_a"],
            )
        )
        yield replace_ani(original, ref, item)


def write_xyz(path, batch):
    row = batch.to_pylist()[0]
    lattice = " ".join(f"{x:.9g}" for v in row["cell_angstrom"] for x in v)
    pbc = " ".join("T" if b else "F" for b in row["pbc"])
    with path.open("w") as f:
        print(row["n_atoms"], file=f)
        print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="{pbc}"', file=f)
        for number, xyz in zip(row["atomic_numbers"], row["positions_angstrom"], strict=True):
            print(SYMBOLS[number], *(f"{x:.9g}" for x in xyz), file=f)


def extract(
    root,
    dest,
    *,
    split="train",
    source=None,
    composition=None,
    geometry=None,
    required=(),
    keep_repeats=False,
    allow_suspect=False,
    ani_reference=False,
    limit=None,
    per_source=None,
    seed=None,
    xyz=False,
    extxyz=False,
    sha256=None,
):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Use a new output directory")
    if per_source is not None and limit is not None:
        raise ValueError("Choose a total limit or a limit per source")
    if per_source is None and limit is None:
        limit = 8
    count = per_source if per_source is not None else limit
    if (
        split not in ("train", "validation", "test", "audit")
        or type(count) is not int
        or not 1 <= count <= 10000
        or set(required) - set(LABELS)
    ):
        raise ValueError("Unknown selection or limit outside 1 to 10000")
    manifest = root / "manifest.json"
    tag = digest(manifest)
    if sha256 and tag != sha256:
        raise ValueError("Unexpected snapshot manifest")
    files = index.load(manifest)["files"]
    if extxyz and allow_suspect:
        raise ValueError(
            "Extended XYZ exports require aligned forces. Omit --allow-suspect-forces."
        )
    ani_reference = ani_reference or extxyz
    if ani_reference and allow_suspect:
        raise ValueError("Choose either the original or the suspect ANI force arrays")
    if (
        "forces" in required
        and not (allow_suspect or ani_reference)
        and not force_policy.trusted(source)
    ):
        raise ValueError(
            f"Suspect force order for {source}. Use --ani-reference or --allow-suspect-forces for raw diagnostics."
        )
    candidates = matches(
        root, files, split, source, composition, geometry, required, allow_suspect or ani_reference
    )
    selected = choose(candidates, count, keep_repeats, seed, per_source=per_source is not None)
    if not selected:
        raise ValueError("No matching frames in the selected split")
    role = "audit" if split == "audit" else "pool"
    selected.sort(key=lambda row: (frame_key(row, role), row["frame_row"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".subset-") as tmp:
        out = Path(tmp) / "selected"
        out.mkdir()
        paths = {}
        replacements = []
        batches = resolve(root, files, role, selected)
        if ani_reference:
            batches = with_reference(root, files, role, selected, batches, replacements)
        with pq.ParquetWriter(out / "frames.parquet", SCHEMA, compression="zstd") as stream:
            for i, batch in enumerate(batches):
                stream.write_batch(batch)
                if xyz:
                    name = f"{i:04d}.xyz"
                    write_xyz(out / name, batch)
                    paths[name] = digest(out / name)
        paths["frames.parquet"] = digest(out / "frames.parquet")
        result = dict(
            snapshot_sha256=tag,
            query=dict(
                split=split,
                source=source,
                composition=composition,
                geometry=geometry,
                required=list(required),
                keep_repeats=keep_repeats,
                allow_suspect_forces=allow_suspect,
                ani_reference=ani_reference,
                limit=limit,
                **({"per_source": per_source} if per_source is not None else {}),
                seed=seed,
                **({"extxyz": True} if extxyz else {}),
            ),
            ani_reference_rows=replacements,
            suspect_force_rows=[
                i
                for i, r in enumerate(selected)
                if r["has_forces"]
                and not force_policy.trusted(r["source"])
                and not (ani_reference and r["source"] == "ani2x")
            ],
            rows=len(selected),
            distinct=len({r["geometry_sha256"] for r in selected}),
            files=paths,
            entries=selected,
        )
        if extxyz:
            from .extxyz import export

            export(root, files, out, result)
        atomic_json(out / "selection.json", result)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Selection path appeared during extraction")
        out.rename(dest)
    return result
