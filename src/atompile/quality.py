"""Diagnostics for isolated molecules and paired force labels in two ColabFit ANI mirrors."""

from __future__ import annotations

import itertools
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

from . import index, overlap, records
from .catalog import Catalog
from .fetch import atomic_json, check_receipt, digest, on_disk

ANI = ("ani1x", "ani2x")
VERSION = "force-diagnostics-v1"
# A large residual is a diagnostic, not grounds for silently reassigning force vectors.
LARGE_TORQUE_EV = 0.05
LARGE_RESIDUAL_A = 0.1
MATCH_EV_A = 1e-4
SCHEMA = pa.schema(
    {
        "source": pa.string(),
        "lock_id": pa.string(),
        "frame_row": pa.int64(),
        "source_row": pa.int64(),
        "n_atoms": pa.int32(),
        "force_norm_ev_a": pa.float64(),
        "net_force_ev_a": pa.float64(),
        "torque_ev": pa.float64(),
        "relative_torque_a": pa.float64(),
        "large_residual": pa.bool_(),
    },
    metadata={b"atompile": VERSION.encode()},
)
PAIR = pa.schema(
    {
        "geometry_sha256": pa.string(),
        "n_atoms": pa.int32(),
        "ani1x_torque_ev": pa.float64(),
        "ani2x_torque_ev": pa.float64(),
        "identity_max_ev_a": pa.float64(),
        "assigned_max_ev_a": pa.float64(),
        "moved": pa.int32(),
        "between_elements": pa.int32(),
        "requires_permutation": pa.bool_(),
        "matches_within_tolerance": pa.bool_(),
    },
    metadata={b"atompile": b"force-order-v1"},
)
TABLES = {"isolated_forces": SCHEMA, "ani_force_order": PAIR}
RAW = {
    "positions": "positions_angstrom",
    "atomic_numbers": "atomic_numbers",
    "atomic_forces": "forces_ev_a",
    "energy": "energy_ev",
    "configuration_id": "configuration",
}


def residuals(n, x, f):
    """Translation and rotation residuals in the original row order, per isolated cluster."""
    x = np.asarray(x, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n = np.asarray(n, dtype=np.int64)
    if (
        n.ndim != 1
        or not len(n)
        or (n <= 0).any()
        or x.shape != (n.sum(), 3)
        or f.shape != x.shape
        or not np.isfinite(f).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Misaligned force labels")
    starts = np.r_[0, np.cumsum(n)[:-1]]
    center = np.add.reduceat(x, starts, axis=0) / n[:, None]
    tau = np.cross(x - np.repeat(center, n, axis=0), f)
    norm = np.sqrt(np.add.reduceat((f * f).sum(1), starts))
    net = np.linalg.norm(np.add.reduceat(f, starts, axis=0), axis=1)
    torque = np.linalg.norm(np.add.reduceat(tau, starts, axis=0), axis=1)
    scaled = np.divide(torque, norm, out=np.zeros_like(norm), where=norm > 0)
    flag = (torque > LARGE_TORQUE_EV) & (scaled > LARGE_RESIDUAL_A)
    return dict(
        force_norm_ev_a=norm,
        net_force_ev_a=net,
        torque_ev=torque,
        relative_torque_a=scaled,
        large_residual=flag,
    )


def compare(z, left, right):
    """Minimize total squared force distance without using atom identity or positions."""
    z, a, b = np.asarray(z), np.asarray(left, float), np.asarray(right, float)
    if a.shape != (len(z), 3) or a.shape != b.shape or not len(a):
        raise ValueError("Mismatched ANI comparison")
    cost = np.sum((a[:, None] - b[None, :]) ** 2, axis=2)
    i, j = linear_sum_assignment(cost)
    error = float(np.sqrt(cost[i, j].max()))
    identity = float(np.sqrt(cost[i, i].max()))
    match = error <= MATCH_EV_A
    return dict(
        identity_max_ev_a=identity,
        assigned_max_ev_a=error,
        moved=int((i != j).sum()),
        between_elements=int((z[i] != z[j]).sum()),
        requires_permutation=match and identity > MATCH_EV_A,
        matches_within_tolerance=match,
    )


def source_check(raw, table):
    """Replay all retained ANI fields from their pinned inputs, without normalization helpers."""
    targets = table["source_row"].to_numpy()
    if not len(targets) or targets[0] < 0 or (np.diff(targets) <= 0).any():
        raise ValueError("Unexpected ANI row order")
    offset = 0
    for batch in pq.ParquetFile(raw).iter_batches(8192, columns=list(RAW), use_threads=False):
        lo, hi = np.searchsorted(targets, [offset, offset + len(batch)])
        if lo < hi:
            view = batch.take(pa.array(targets[lo:hi] - offset))
            for key, name in RAW.items():
                col = table[name].slice(lo, hi - lo).combine_chunks()
                if col.null_count or not col.equals(pc.cast(view[key], col.type)):
                    raise ValueError(f"Changed ANI field {key} in source block {offset}")
        offset += len(batch)
    if targets[-1] >= offset:
        raise ValueError("Missing ANI rows")


def paired(folder, summary):
    pairs = defaultdict(dict)
    keys = set()
    for name, info in summary["files"].items():
        if Path(name).name != name or digest(folder / name) != info["sha256"]:
            raise ValueError("Changed source comparison")
        data = pq.ParquetFile(folder / name).read()
        if not data.schema.equals(overlap.SCHEMA) or len(data) != info["rows"]:
            raise ValueError("Invalid cross-source table")
        mask = pc.and_(
            *(
                pc.equal(data[k].combine_chunks().field("source"), s)
                for k, s in zip(("left", "right"), ANI, strict=True)
            )
        )
        for r in data.filter(mask).to_pylist():
            sha = r["geometry_sha256"]
            if sha in keys or not r["both_forces"]:
                raise ValueError("Inconsistent ANI comparison")
            keys.add(sha)
            for side in ("left", "right"):
                locator = r[side]
                dest = pairs[locator["lock_id"]]
                i = locator["frame_row"]
                if i in dest:
                    raise ValueError("Repeated ANI frame")
                dest[i] = (sha, locator["source_row"], r["split"])
    if not keys or len(keys) != summary["summary"]["ani1x/ani2x"]["pairs"]:
        raise ValueError("Mismatched ANI coverage")
    return pairs


def audit_block(batch, token, start, wanted, matches):
    name = batch["source"][0].as_py()
    counts = batch["n_atoms"].to_numpy()
    size = records.lens(batch["forces_ev_a"])
    pbc = batch["pbc"].flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
    selected = np.flatnonzero((size > 0) & ~pbc.any(1))
    if (wanted or name in ANI) and len(selected) != len(batch):
        raise ValueError("Missing isolated ANI labels")
    if not len(selected):
        return None
    n = counts[selected]
    result = batch.take(pa.array(selected))
    for k in ("positions_angstrom", "forces_ev_a"):
        if not records.exact_shape(result[k], n):
            raise ValueError("Invalid per-site labels")

    def matrix(name):
        return result[name].flatten().flatten().to_numpy().reshape(-1, 3)

    forces = matrix("forces_ev_a")
    values = residuals(n, matrix("positions_angstrom"), forces)
    if wanted:
        keep = [i for i in range(len(batch)) if i + start in wanted]
        if keep:
            take = batch.take(pa.array(keep))
            hashes = index.hex_column(index.batch_keys(take)[0]).to_pylist()
            bounds = np.r_[0, np.cumsum(n)]
            for i, key in enumerate(keep):
                sha, row, split = wanted[key + start]
                if hashes[i] != sha or result["source_row"][key].as_py() != row:
                    raise ValueError("ANI locator changed")
                matches[sha][name] = (
                    split,
                    result["atomic_numbers"][key].as_py(),
                    values["torque_ev"][key],
                    forces[bounds[key] : bounds[key + 1]].copy(),
                )
    return pa.RecordBatch.from_pydict(
        dict(
            source=result["source"],
            lock_id=pa.repeat(token, len(n)),
            frame_row=selected + start,
            source_row=result["source_row"],
            n_atoms=n,
            **values,
        ),
        schema=SCHEMA,
    )


def compare_all(matches, expected):
    if len(matches) != expected:
        raise ValueError("Missing shared geometries")
    records = defaultdict(list)
    for key, row in sorted(matches.items()):
        if set(row) != set(ANI):
            raise ValueError("Unpaired ANI observation")
        a, z, t1, f = row[ANI[0]]
        b, other, t2, g = row[ANI[1]]
        if a != b or z != other:
            raise ValueError("ANI geometry mismatch")
        records[a].append(
            dict(
                geometry_sha256=key,
                n_atoms=len(z),
                ani1x_torque_ev=float(t1),
                ani2x_torque_ev=float(t2),
                **compare(z, f, g),
            )
        )
    return records


def summary(values):
    return np.quantile(values, [0, 0.1, 0.5, 0.9, 0.99, 1]).tolist()


def order_report(rows):
    tally = Counter()
    for r in rows:
        tally["geometries"] += 1
        tally["atoms"] += r["n_atoms"]
        tally["matched"] += int(r["matches_within_tolerance"])
        tally["identity"] += int(r["identity_max_ev_a"] <= MATCH_EV_A)
        tally["reordered"] += int(r["requires_permutation"])
        if r["requires_permutation"]:
            tally["moved_atoms"] += r["moved"]
            tally["between_elements"] += r["between_elements"]
            tally["ani1x_smaller_torque"] += int(r["ani1x_torque_ev"] < r["ani2x_torque_ev"])
    report = dict(tally)
    for key in ("ani1x_torque_ev", "ani2x_torque_ev", "identity_max_ev_a", "assigned_max_ev_a"):
        report[key] = summary([r[key] for r in rows])
    return report


def build(inventory, root, cache, comparisons, dest):
    meta, sources, roles = index.inventory(inventory)
    proof = comparisons / "manifest.json"
    doc = index.load(proof)
    if (
        digest(Path(overlap.__file__)) != doc["producer"]
        or doc["inventory"] != meta["inventory_sha256"]
        or dest.exists()
    ):
        raise ValueError("Wrong source comparison or existing destination")
    linked = paired(comparisons, doc)
    matches = defaultdict(dict)
    catalog = {e.token: e for e in Catalog.load().shards}
    report = dict(
        version=VERSION,
        producer=digest(Path(__file__)),
        inventory=doc["inventory"],
        comparisons=digest(proof),
        raw_replay={},
        isolated={},
        files={},
        quantiles=[0, 0.1, 0.5, 0.9, 0.99, 1],
        criteria=dict(
            torque_ev=LARGE_TORQUE_EV, relative_torque_a=LARGE_RESIDUAL_A, match_ev_a=MATCH_EV_A
        ),
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        output = Path(tmp) / "quality"
        output.mkdir()

        def write(what, split, data, label):
            name = f"{what}-{label}.parquet"
            if name in report["files"]:
                raise ValueError("Duplicate force table")
            pq.write_table(data, output / name, compression="zstd")
            report["files"][name] = dict(
                config=what, split=split, rows=len(data), sha256=digest(output / name)
            )

        for source, entries in itertools.groupby(sources, key=lambda r: r["source"]):
            batches = []
            total = 0
            chunks = []
            for entry in entries:
                token = entry["lock_id"]
                table = root / entry["frame_file"]
                if digest(table) != entry["frame_sha256"] or not pq.ParquetFile(
                    table
                ).schema_arrow.equals(records.SCHEMA):
                    raise ValueError("Changed frame table")
                if source in ANI:
                    shard = catalog[token]
                    path = on_disk(shard, cache)
                    receipt = check_receipt(shard, path, rehash=True)
                    if (
                        receipt.sha256 != entry["sha256"]
                        or receipt.sha256 != shard.checksum.split(":")[1]
                    ):
                        raise ValueError("Changed ANI raw object")
                    source_check(
                        path,
                        pq.ParquetFile(table).read(
                            columns=["source_row", *RAW.values()], use_threads=False
                        ),
                    )
                    report["raw_replay"][token] = dict(
                        source=source, rows=entry["frames"], sha256=receipt.sha256
                    )
                offset = 0
                columns = [
                    "source",
                    "source_row",
                    "n_atoms",
                    "positions_angstrom",
                    "forces_ev_a",
                    "pbc",
                ]
                if source in ANI:
                    columns += ["atomic_numbers", "cell_angstrom"]
                for batch in pq.ParquetFile(table).iter_batches(
                    4096, columns=columns, use_threads=False
                ):
                    view = audit_block(batch, token, offset, linked.get(token), matches)
                    offset += len(batch)
                    if view is None:
                        continue
                    batches.append(view)
                    total += len(view)
                    if sum(len(b) for b in batches) >= 200000:
                        data = pa.Table.from_batches(batches)
                        write("isolated_forces", roles[source], data, f"{source}-{len(chunks):04d}")
                        chunks.append(data.select(SCHEMA.names[5:]))
                        batches.clear()
                if offset != entry["frames"]:
                    raise ValueError("Missing frame rows")
            if not total:
                continue
            if batches:
                data = pa.Table.from_batches(batches)
                write("isolated_forces", roles[source], data, f"{source}-{len(chunks):04d}")
                chunks.append(data.select(SCHEMA.names[5:]))
            stats = pa.concat_tables(chunks)
            flagged = int(pc.sum(stats["large_residual"]).as_py())
            print(source, "isolated", total, "large", flagged, flush=True)
            report["isolated"][source] = dict(
                rows=total,
                large=flagged,
                **{k: summary(stats[k].to_numpy()) for k in SCHEMA.names[5:-1]},
            )
        paired_rows = compare_all(matches, doc["summary"]["ani1x/ani2x"]["pairs"])
        for split, rows in paired_rows.items():
            write("ani_force_order", split, pa.Table.from_pylist(rows, schema=PAIR), split)
        report["order"] = order_report([r for rows in paired_rows.values() for r in rows])
        atomic_json(output / "manifest.json", report)
        output.rename(dest)
    return report


def add_release(package, folder, comparisons):
    path = folder / "manifest.json"
    info = index.load(path)
    if (
        info["version"] != VERSION
        or info["producer"] != digest(Path(__file__))
        or info["comparisons"] != digest(comparisons / "manifest.json")
    ):
        raise ValueError("Wrong diagnostic manifest")
    totals = Counter()
    for name, item in info["files"].items():
        kind = item["config"]
        allowed = (
            ("pool", "audit")
            if kind == "isolated_forces"
            else ("train", "validation", "test", "audit")
        )
        if (
            Path(name).name != name
            or item["split"] not in allowed
            or kind not in TABLES
            or not pq.ParquetFile(folder / name).schema_arrow.equals(TABLES[kind])
        ):
            raise ValueError("Wrong diagnostic row schema or partition")
        package.table(kind, item["split"], folder / name, rows=item["rows"], sha256=item["sha256"])
        totals[kind] += item["rows"]
    if (
        totals["ani_force_order"] != info["order"]["geometries"]
        or totals["isolated_forces"] != sum(v["rows"] for v in info["isolated"].values())
        or any(
            sum(v["rows"] for v in info["raw_replay"].values() if v["source"] == name)
            != info["isolated"][name]["rows"]
            for name in ANI
        )
    ):
        raise ValueError("Incomplete diagnostics")
    package.add(path, "provenance/force_diagnostics.json")
