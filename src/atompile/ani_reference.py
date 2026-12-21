"""Independently match the authors' ANI-2x forces to the atom order of the stored frames."""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import ani, index, quality, records
from .fetch import atomic_json, check_receipt, digest, on_disk, verify
from .grids import HARTREE_EV

MEMBER = "final_h5/ANI-2x-wB97X-631Gd.h5"
SIZE = 6584876856
CONFORMERS = 9651712
VERSION = "ani-reference-v1"
MAX_DISTANCE_A = 1e-5
MAX_RELATIVE_ENERGY = 1e-7
MAX_FORCE_DIFFERENCE = 1e-4
CONFIG = "ani_reference"
SCHEMA = pa.schema(
    {
        "lock_id": pa.string(),
        "frame_row": pa.int64(),
        "source_row": pa.int64(),
        "n_atoms": pa.int32(),
        "reference_row": pa.int64(),
        "native_indices": pa.list_(pa.int16()),
        "positions_max_error_a": pa.float64(),
        "energy_delta_ev": pa.float64(),
        "forces_ev_a": records.VECTORS,
        "max_error_ev_a": pa.float64(),
        "different": pa.bool_(),
        "raw_large_residual": pa.bool_(),
        "reference_large_residual": pa.bool_(),
        "raw_torque_ev": pa.float64(),
        "reference_torque_ev": pa.float64(),
        "direction_sites": pa.int32(),
        "changed_direction": pa.int32(),
    },
    metadata={b"atompile": VERSION.encode()},
)


@contextmanager
def original(cache, reserve):
    """Accept one fixed regular member with known size. Never use tar-supplied output paths."""
    file = on_disk(ani.OBJECT, cache)
    receipt = check_receipt(ani.OBJECT, file, rehash=True)
    if receipt != verify(ani.OBJECT, file):
        raise ValueError("Original ANI digest mismatch")
    if shutil.disk_usage(cache).free < reserve + SIZE:
        raise ValueError("Insufficient scratch reserve")
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        out = Path(temp) / "original.h5"
        with tarfile.open(file, "r|gz") as archive:
            for member in archive:
                if (
                    member.name != MEMBER
                    or not member.isfile()
                    or member.size != SIZE
                    or member.issparse()
                    or out.exists()
                ):
                    raise ValueError("Unexpected archive contents")
                with archive.extractfile(member) as src, out.open("xb") as dest:
                    shutil.copyfileobj(src, dest, 2**20)
        if not out.exists() or out.stat().st_size != SIZE:
            raise ValueError("Missing original ANI-2x table")
        yield (
            out,
            dict(
                object=asdict(ani.OBJECT),
                sha256=receipt.sha256,
                member=MEMBER,
                member_bytes=SIZE,
                member_sha256=digest(out),
                records=CONFORMERS,
            ),
        )


def arrays(path, required):
    """Read only numeric datasets of expected dimensions. Bound total size independently."""
    import h5py

    total = 0
    result = {}
    with h5py.File(path, "r") as f:
        for key in f:
            if (
                not key.isdigit()
                or not 2 <= int(key) <= 63
                or key != f"{int(key):03d}"
                or not isinstance(f.get(key, getlink=True), h5py.HardLink)
            ):
                raise ValueError("Unexpected ANI group")
            group = f[key]
            n = int(key)
            group_values = {}
            count = None
            for field, shape in (
                ("species", (n,)),
                ("coordinates", (n, 3)),
                ("energies", ()),
                ("forces", (n, 3)),
            ):
                if not isinstance(group.get(field, getlink=True), h5py.HardLink):
                    raise ValueError("Unexpected ANI dataset")
                data = group[field]
                if (
                    not isinstance(data, h5py.Dataset)
                    or data.is_virtual
                    or data.external
                    or data.dtype.kind not in "iuf"
                    or data.dtype.itemsize > 8
                    or len(data.shape) < 1
                    or data.shape[1:] != shape
                    or not 0 < data.shape[0] <= 2000000
                    or data.compression not in (None, "gzip", "lzf")
                    or (count is not None and count != data.shape[0])
                ):
                    raise ValueError(
                        f"Unexpected original field {key}/{field} {data.dtype} {data.shape}"
                    )
                count = data.shape[0]
                if field == "species":
                    total += count
                if total > CONFORMERS:
                    raise ValueError("Unexpected number of ANI structures")
                if str(n) in required:
                    if required[str(n)]["maximum"] >= count or required[str(n)]["minimum"] < 0:
                        raise ValueError("Invalid original reference")
                    group_values[field] = data[...]
                    if not np.isfinite(group_values[field]).all():
                        raise ValueError(f"Invalid numeric data in {key}/{field}")
            if group_values:
                result[n] = group_values
    if total != CONFORMERS or set(result) != set(map(int, required)):
        raise ValueError(f"Incomplete original ANI table ({total} structures)")
    return result


def order(numbers, xyz, native_z, native_xyz):
    """Determine the unique bijection using only element and absolute position."""
    z, x, numbers, xyz = (np.asarray(a) for a in (native_z, native_xyz, numbers, xyz))
    if (
        z.ndim != 2
        or z.shape != numbers.shape
        or x.shape != (*z.shape, 3)
        or x.shape != xyz.shape
        or not np.isfinite(x).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Mismatched shapes")
    d = np.sum((xyz[:, :, None, :].astype(float) - x[:, None, :, :]) ** 2, axis=3)
    same = (numbers[:, :, None] == z[:, None, :]) & (d <= MAX_DISTANCE_A**2)
    if (same.sum(1) != 1).any() or (same.sum(2) != 1).any():
        raise ValueError("No unique position and element match")
    matches = np.argmax(same, axis=2)
    return matches, np.sqrt(d[same].reshape(z.shape).max(1))


def reference(dataset, local, rows):
    """Use coordinates to pair sites before looking at either force label."""
    n = local["n_atoms"].to_numpy()
    count, size = len(n), int(n[0])
    if not np.all(n == size) or np.any(rows < 0) or np.any(rows >= len(dataset["species"])):
        raise ValueError("Invalid group")
    numbers = local["atomic_numbers"].flatten().to_numpy().reshape(count, size)
    xyz = local["positions_angstrom"].flatten().flatten().to_numpy().reshape(count, size, 3)
    indices, distance = order(numbers, xyz, dataset["species"][rows], dataset["coordinates"][rows])
    energies = dataset["energies"][rows].astype(float) * HARTREE_EV
    delta = energies - local["energy_ev"].to_numpy()
    if not np.all(abs(delta) <= MAX_RELATIVE_ENERGY * np.maximum(1, abs(energies))):
        raise ValueError(f"Original energies disagree, max {np.max(abs(delta))} eV")
    if not records.exact_shape(local["forces_ev_a"], n):
        raise ValueError("Missing raw forces")
    raw = local["forces_ev_a"].flatten().flatten().to_numpy().reshape(count, size, 3).astype(float)
    aligned = (dataset["forces"][rows[:, None], indices].astype(float) * HARTREE_EV).astype(
        np.float32
    )
    if not np.isfinite(aligned).all() or not np.isfinite(raw).all():
        raise ValueError("Invalid forces")
    error = np.linalg.norm(aligned - raw, axis=2).max(1)

    def diagnostics(f):
        return quality.residuals(n, xyz.reshape(-1, 3), f.reshape(-1, 3))

    q1, q2 = diagnostics(raw), diagnostics(aligned)

    def labels(values):
        length = np.linalg.norm(values, axis=2)
        grid = np.sort(np.abs(values), axis=2)
        eligible = (length > 0.05) & (length < 30) & (grid[:, :, 1] <= 0.93 * grid[:, :, 2])
        axis = abs(values).argmax(2)
        negative = np.take_along_axis(values, axis[:, :, None], axis=2)[:, :, 0] < 0
        return eligible, 2 * axis + negative

    v1, a1 = labels(raw)
    v2, a2 = labels(aligned.astype(float))
    mask = v1 & v2
    return dict(
        indices=indices,
        aligned=aligned,
        positions_max_error_a=distance,
        energy_delta_ev=delta,
        max_error_ev_a=error,
        different=error > MAX_FORCE_DIFFERENCE,
        raw_large_residual=q1["large_residual"],
        reference_large_residual=q2["large_residual"],
        raw_torque_ev=q1["torque_ev"],
        reference_torque_ev=q2["torque_ev"],
        direction_sites=mask.sum(1),
        changed_direction=(mask & (a1 != a2)).sum(1),
    )


def transform(batch, token, start, targets, original):
    if not batch["source_row"].equals(targets["source_row"]) or not batch["n_atoms"].equals(
        targets["n_atoms"]
    ):
        raise ValueError("Wrong ANI reference locator")
    counts = batch["n_atoms"].to_numpy()
    ids = targets["original"]
    if not (records.lens(ids) == 1).all():
        raise ValueError("Need one unique original ID per row")
    ids = ids.flatten().to_numpy()
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
    atoms = np.empty(offsets[-1], np.int16)
    forces = np.empty((offsets[-1], 3), np.float32)
    values = {}
    for size in np.unique(counts):
        keep = np.flatnonzero(counts == size)
        # Limit pairwise distance scratch for large clusters.
        for first in range(0, len(keep), 512):
            idx = keep[first : first + 512]
            selected = batch.take(pa.array(idx))
            result = reference(original[size], selected, ids[idx])
            sites = offsets[idx, None] + np.arange(size)
            atoms[sites] = result.pop("indices")
            forces[sites] = result.pop("aligned")
            for key, data in result.items():
                if key not in values:
                    values[key] = np.empty(len(batch), data.dtype)
                values[key][idx] = data
    vecs = pa.ListArray.from_arrays(
        pa.array(np.arange(len(atoms) + 1, dtype=np.int32) * 3), pa.array(forces.ravel())
    )
    return pa.RecordBatch.from_pydict(
        dict(
            lock_id=pa.repeat(token, len(batch)),
            frame_row=np.arange(start, start + len(batch)),
            source_row=batch["source_row"],
            n_atoms=counts,
            reference_row=ids,
            native_indices=pa.ListArray.from_arrays(offsets, pa.array(atoms)),
            forces_ev_a=pa.ListArray.from_arrays(offsets, vecs),
            **values,
        ),
        schema=SCHEMA,
    )


def summarize(table):
    changed = table["different"].to_numpy()
    flagged = table["raw_large_residual"].to_numpy()
    torque = table["raw_torque_ev"].to_numpy()
    fixed = table["reference_torque_ev"].to_numpy()
    return dict(
        rows=len(table),
        sites=int(table["n_atoms"].to_numpy().sum()),
        largest_energy_delta_ev=float(abs(table["energy_delta_ev"].to_numpy()).max()),
        largest_coordinate_distance_a=float(table["positions_max_error_a"].to_numpy().max()),
        max_force_change_ev_a=float(table["max_error_ev_a"].to_numpy().max()),
        different=int(changed.sum()),
        smaller_torque_when_different=int((changed & (fixed < torque)).sum()),
        flagged=int(flagged.sum()),
        flagged_and_different=int((flagged & changed).sum()),
        reference_flagged=int(table["reference_large_residual"].to_numpy().sum()),
        direction_sites=int(table["direction_sites"].to_numpy().sum()),
        changed_direction=int(table["changed_direction"].to_numpy().sum()),
    )


def build(cache, root, dest, reserve):
    if dest.exists():
        raise FileExistsError(dest)
    locators = cache / "links"
    inputs = index.load(locators / "manifest.json")
    check = root / "quality" / "manifest.json"
    if (
        inputs["quality"] != digest(check)
        or inputs["code"] != digest(Path(ani.__file__))
        or any(v["repeats"] for v in inputs["groups"].values())
    ):
        raise ValueError("Unexpected ANI locators")
    report = dict(
        version=VERSION,
        producer=digest(Path(__file__)),
        links_producer=inputs["code"],
        links=digest(locators / "manifest.json"),
        quality=inputs["quality"],
        thresholds=dict(
            positions_a=MAX_DISTANCE_A,
            relative_energy=MAX_RELATIVE_ENERGY,
            different_force_ev_a=MAX_FORCE_DIFFERENCE,
        ),
        hartree_ev=HARTREE_EV,
        files={},
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with original(cache, reserve) as (path, metadata):
        print("Verified", metadata["member"], metadata["member_sha256"], flush=True)
        report["reference"] = metadata
        source = arrays(path, inputs["groups"])
    print("Read", CONFORMERS, "reference systems", flush=True)
    overall = []
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "matched"
        folder.mkdir()
        for j, (token, file) in enumerate(inputs["objects"].items(), 1):
            name = token[:16] + ".parquet"
            frame = root / "frames" / "ani2x" / name
            if digest(frame) != file["frame_sha256"] or digest(locators / name) != file["sha256"]:
                raise ValueError("Changed ANI coordinates or locator")
            table = pq.ParquetFile(frame)
            joins = pq.ParquetFile(locators / name).read(use_threads=False).combine_chunks()
            if len(joins) != file["rows"] or table.metadata.num_rows != len(joins):
                raise ValueError("Incomplete ANI table")
            rows = 0
            with pq.ParquetWriter(folder / name, SCHEMA, compression="zstd") as writer:
                for b in table.iter_batches(batch_size=4096, use_threads=False):
                    got = joins.slice(rows, len(b)).to_batches()[0]
                    batch = transform(b, token, rows, got, source)
                    writer.write_batch(batch)
                    overall.append(
                        batch.select(
                            [
                                k
                                for k in SCHEMA.names
                                if k
                                not in (
                                    "forces_ev_a",
                                    "native_indices",
                                    "lock_id",
                                    "frame_row",
                                    "source_row",
                                    "reference_row",
                                )
                            ]
                        )
                    )
                    rows += len(batch)
            report["files"][name] = dict(
                lock_id=token,
                rows=rows,
                object=file["source"],
                sha256=digest(folder / name),
                frame_sha256=file["frame_sha256"],
            )
            if j % 10 == 0 or j == 1:
                print("Matched", j, "objects", sum(len(b) for b in overall), "rows", flush=True)
        report["summary"] = summarize(pa.Table.from_batches(overall))
        validate(report, check)
        atomic_json(folder / "manifest.json", report)
        folder.rename(dest)
    return report


def validate(info, check):
    basis = index.load(check)
    expected = {t for t, v in basis["raw_replay"].items() if v["source"] == "ani2x"}
    if (
        info["version"] != VERSION
        or info["producer"] != digest(Path(__file__))
        or info["links_producer"] != digest(Path(ani.__file__))
        or digest(check) != info["quality"]
        or info["reference"]["object"] != asdict(ani.OBJECT)
        or info["reference"]["member"] != MEMBER
        or info["reference"]["member_bytes"] != SIZE
        or info["reference"]["records"] != CONFORMERS
        or info["summary"]["rows"] != basis["isolated"]["ani2x"]["rows"]
        or info["summary"]["flagged"] != basis["isolated"]["ani2x"]["large"]
        or {v["lock_id"] for v in info["files"].values()} != expected
        or len(info["files"]) != len(expected)
    ):
        raise ValueError("Incomplete or changed ANI archive audit")
    for name, item in info["files"].items():
        token = item["lock_id"]
        if name != token[:16] + ".parquet" or item["rows"] != basis["raw_replay"][token]["rows"]:
            raise ValueError("Inconsistent ANI row count")


def add_release(package, folder, checks):
    manifest = folder / "manifest.json"
    info = index.load(manifest)
    validate(info, checks / "manifest.json")
    for name, item in info["files"].items():
        key = "ani2x-" + name
        if (
            not pq.ParquetFile(folder / name).schema_arrow.equals(SCHEMA)
            or package.files["data/frames/pool/" + key]["sha256"] != item["frame_sha256"]
        ):
            raise ValueError("ANI frame links disagree")
        package.table(
            CONFIG, "pool", folder / name, key=key, rows=item["rows"], sha256=item["sha256"]
        )
    package.add(manifest, "provenance/ani_reference.json")
