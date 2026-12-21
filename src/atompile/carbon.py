"""A compact force dataset for elemental carbon and hydrocarbons, built from AtomPile."""

from __future__ import annotations

import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import index, quality, release, stream
from .fetch import GB, atomic_json, digest
from .records import exact_shape, lens
from .resources import CARDS
from .sft import Parent

NAME = "carbon_forces"
VERSION = "atompile-carbon-v1"
MD22_INPUT = "data/md22_sequence/audit/md22_sequence.parquet"
MD22_OUTPUT = "provenance/md22_sequence.parquet"
SPLITS = ("train", "validation", "test", "audit")
NOTICES = (
    "catalog.json",
    "objects.csv",
    "selection.json",
    "geometry_index.json",
    "ani_reference.json",
    "force_diagnostics.json",
)
SCORES = ("force_norm_ev_a", "net_force_ev_a", "torque_ev", "relative_torque_a", "large_residual")
SCHEMA = pa.schema(
    [
        *stream.SCHEMA,
        pa.field("split", pa.string()),
        pa.field("n_carbon", pa.int32()),
        *(quality.SCHEMA.field(k) for k in SCORES),
    ],
    metadata={b"atompile": VERSION.encode()},
)


def mask(batch):
    """Select by actual site numbers independently of the composition index."""
    lengths = lens(batch["atomic_numbers"])
    flat = pc.list_flatten(batch["atomic_numbers"])
    if not len(lengths) or (lengths < 1).any() or flat.null_count:
        raise ValueError("Invalid atom list")
    z = flat.to_numpy()
    start = lengths.cumsum() - lengths
    return np.logical_and.reduceat((z == 1) | (z == 6), start) & np.logical_or.reduceat(
        z == 6, start
    )


def _vectors(values):
    return pc.list_flatten(pc.list_flatten(values)).to_numpy().reshape(-1, 3)


def annotate(data, split):
    """Rebuild each geometry key and validate the origin and shape of every label."""
    if split not in SPLITS or not data.schema.equals(stream.SCHEMA) or not mask(data).all():
        raise ValueError("Expected carbon or a hydrocarbon from the aligned frame stream")
    keys, groups, assignments, pbc = index.batch_keys(data)
    if (
        not index.hex_column(keys).equals(data["geometry_sha256"])
        or groups != data["group"].to_pylist()
        or assignments != data["composition_split"].to_pylist()
        or not data["in_audit"].equals(pa.repeat(split == "audit", len(data)))
        or (split != "audit" and set(assignments) != {split})
    ):
        raise ValueError("Wrong coordinates, composition or split")
    n = data["n_atoms"].to_numpy().astype(np.int64)
    source = data["source"]
    if source.null_count or not pc.all(pc.equal(source, source[0])).as_py():
        raise ValueError("Expected one source per input batch")
    ani = source[0].as_py() == "ani2x"
    if (
        not exact_shape(data["forces_ev_a"], n)
        or data["force_discrepancy"].null_count != (0 if ani else len(data))
        or not data["force_origin"].equals(
            pa.repeat("ani_reference" if ani else "frame", len(data))
        )
    ):
        raise ValueError("Missing or incorrectly assigned force data")
    starts = n.cumsum() - n
    z = pc.list_flatten(data["atomic_numbers"]).to_numpy()
    n_carbon = np.add.reduceat(z == 6, starts, dtype=np.int32)
    f = _vectors(data["forces_ev_a"])
    maxima = np.maximum.reduceat(np.linalg.norm(f, axis=1), starts)
    if not np.allclose(maxima, data["max_force_ev_a"].to_numpy(), rtol=5e-6, atol=1e-7):
        raise ValueError("The reported force maximum differs from the vector data")
    scores = quality.residuals(n, _vectors(data["positions_angstrom"]), f)
    extra = [pa.array(scores[k], mask=(pbc != 0) if k in SCORES[2:] else None) for k in SCORES]
    return pa.record_batch(
        [*data.columns, pa.repeat(split, len(data)), pa.array(n_carbon), *extra], schema=SCHEMA
    )


def totals(b):
    return Counter(
        frames=len(b),
        atoms=pc.sum(b["n_atoms"]).as_py(),
        carbon=pc.sum(b["n_carbon"]).as_py(),
        energies=len(b) - b["energy_ev"].null_count,
        periodic=b["large_residual"].null_count,
        large_residuals=pc.sum(b["large_residual"]).as_py() or 0,
        reference=len(b) - b["force_discrepancy"].null_count,
        changed=pc.sum(b["force_discrepancy"]).as_py() or 0,
        first_within_source=pc.sum(b["first_within_source"]).as_py(),
    )


def batches(parent, split):
    for block in stream.frame_batches(
        parent.root,
        split=split,
        required=("forces",),
        carbon_only=True,
        sha256=parent.sha256,
        batch_size=4096,
    ):
        yield annotate(block, split)


def export(package, parent, split, scratch, reserve, *, limit_sites=3_000_000):
    """Coalesce small source batches into bounded shards in deterministic input order."""
    table = []
    sites = 0
    groups = Counter()
    sources = defaultdict(Counter)
    count = 0

    def flush():
        nonlocal count, sites
        path = scratch / f"part-{count:05d}.parquet"
        if shutil.disk_usage(scratch).free < reserve + GB:
            raise ValueError("Insufficient space for the next carbon shard")
        pq.write_table(
            pa.Table.from_batches(table),
            path,
            compression="zstd",
            compression_level=3,
            row_group_size=4096,
        )
        package.table(NAME, split, path, rows=sum(map(len, table)))
        path.unlink()
        count += 1
        table.clear()
        sites = 0

    for b in batches(parent, split):
        numbers = totals(b)
        sources[b["source"][0].as_py()].update(numbers)
        groups.update(b["group"].to_pylist())
        table.append(b)
        sites += numbers["atoms"]
        if sites >= limit_sites:
            flush()
    if table:
        flush()
    if not count:
        raise ValueError(f"No carbon force records in {split}")
    summary = Counter()
    for item in sources.values():
        summary.update(item)
    return dict(summary), dict(sorted(sources.items())), groups


def build(source, dest, *, sha256=None, card=CARDS / "carbon.md", reserve=8 * GB):
    """Create the independently readable carbon edition from a complete snapshot."""
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(source.resolve()) or reserve < 0:
        raise ValueError("Keep the edition outside the snapshot and reserve nonnegative space")
    parent = Parent(source, sha256)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".carbon-") as temp:
        staging = Path(temp)
        pkg = release.Package(staging / "carbon")
        for name in NOTICES:
            key = "provenance/" + name
            pkg.add(parent.path(key), key, sha256=parent.used[key])
        if "md22_sequence" in parent.counts:
            path = parent.path(MD22_INPUT)
            pkg.add(path, MD22_OUTPUT, sha256=parent.used[MD22_INPUT])
        summaries = {}
        sources = {}
        seen = set()
        grouped = {}
        for split in SPLITS:
            stats, counts, groups = export(pkg, parent, split, staging, reserve)
            if split != "audit":
                if seen.intersection(groups):
                    raise ValueError("Composition leaked between training and evaluation")
                seen.update(groups)
            grouped[split] = dict(sorted(groups.items()))
            summaries[split] = stats
            sources[split] = counts
        if digest(source / "manifest.json") != parent.sha256:
            raise ValueError("Parent changed during conversion")
        meta = dict(
            version=VERSION,
            parent=parent.sha256,
            splits=summaries,
            sources=sources,
            groups=grouped,
            notices=parent.used,
        )
        atomic_json(staging / "edition.json", meta)
        pkg.add(staging / "edition.json", "provenance/edition.json")
        manifest = pkg.finish(card, "AtomPile Carbon", NAME, {"PARENT": parent.sha256})
        report = dict(
            sha256=digest(pkg.path / "manifest.json"),
            parent=parent.sha256,
            rows=sum(item["frames"] for item in summaries.values()),
            sites=sum(item["atoms"] for item in summaries.values()),
            sources=len({name for part in sources.values() for name in part}),
            splits=summaries,
            counts=manifest["counts"],
            bytes=sum(v["bytes"] for v in manifest["files"].values())
            + sum((pkg.path / name).stat().st_size for name in ("README.md", "manifest.json")),
        )
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        pkg.path.rename(dest)
    return report
