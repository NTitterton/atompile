"""Bounded structural views of ColabFit and LeMaterial objects."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .population import populations
from .records import (
    SYMBOLS,
    as_numpy,
    filled,
    focus_every,
    normalized,
    selected,
)

COLABFIT = {
    "configuration_id": "configuration",
    "property_id": "property_id",
    "method": "method",
    "software": "software",
    "atomic_numbers": "atomic_numbers",
    "positions": "positions_angstrom",
    "nsites": "n_atoms",
    "chemical_formula_hill": "formula",
    "pbc": "pbc",
    "cell": "cell_angstrom",
    "energy": "energy_ev",
    "atomic_forces": "forces_ev_a",
    "cauchy_stress": "stress_native",
}
LEMATERIAL = {
    "immutable_id": "series",
    "functional": "method",
    "cartesian_site_positions": "positions_angstrom",
    "lattice_vectors": "cell_angstrom",
    "nsites": "n_atoms",
    "dimension_types": "pbc",
    "chemical_formula_descriptive": "formula",
    "energy": "energy_ev",
    "forces": "forces_ev_a",
    "stress_tensor": "stress_native",
    "bader_charges": "charges_e",
    "relaxation_step": "step",
    "id": "configuration",
}


def encode_symbols(species):
    flat = pc.list_flatten(species)
    numbers = pc.index_in(flat, value_set=pa.array(SYMBOLS, type=flat.type))
    if numbers.null_count:
        unknown = pc.unique(pc.filter(flat, pc.is_null(numbers))).to_pylist()
        raise ValueError(f"Unrecognized atomic symbols {unknown[:3]}")
    offsets = as_numpy(species.offsets)
    return pa.ListArray.from_arrays(offsets - offsets[0], numbers.cast(pa.int16()))


def series(shard, batch):
    """Retain the dataset's name while grouping identifiable trajectory families."""
    names = pc.list_element(pc.list_slice(batch["names"], 0, 1, return_fixed_size_list=True), 0)
    key = shard.source.id
    if shard.source.family == "omat24":
        return pc.replace_substring_regex(
            names, pattern=r"^OMat24__(agm[0-9]+)_.*$", replacement=r"\1"
        )
    if key.startswith("md22-"):
        return filled(key, len(batch))
    if key == "oc25":
        return pc.replace_substring_regex(names, pattern=r"__fid_[0-9]+$", replacement="")
    return names


def colabfit(shard, batch, z):
    data = {dst: batch[src] for src, dst in COLABFIT.items() if src in batch.schema.names}
    data["atomic_numbers"] = z
    if "names" in batch.schema.names:
        data["series"] = series(shard, batch)
    if "stress_native" in data:
        if "cauchy_stress_volume_normalized" in batch.schema.names:
            mask = batch["cauchy_stress_volume_normalized"]
            data["stress_convention"] = pc.if_else(mask, "colabfit ev/a3", "colabfit unnormalized")
        else:
            data["stress_convention"] = "colabfit unspecified"
    return data


def lematerial(shard, batch, z):
    data = {dst: batch[src] for src, dst in LEMATERIAL.items() if src in batch.schema.names}
    data.update(atomic_numbers=z, software="VASP", stress_convention="lemat kbar")
    if "configuration" not in data:
        data["configuration"] = data["series"]
    return data


def read_frames(shard, path, stats, *, every=64, batch_size=4096, signals=None):
    """Inspect every row in an input shard, downsample only outside the focus systems."""
    cf = shard.source.reader == "colabfit"
    if cf:
        needed = set(COLABFIT) | {"names", "cauchy_stress_volume_normalized"}
        if shard.source.id == "omol25":
            needed.add("property_metadata")
            batch_size = min(batch_size, 2048)
            if signals is None:
                raise ValueError("OMol25 requires an electronic state table")
    elif shard.source.reader in ("density", "trajectory"):
        needed = set(LEMATERIAL) | {"species_at_sites"}
    else:
        raise ValueError(f"Unsupported Parquet schema for {shard.key}")
    file = pq.ParquetFile(path)
    columns = sorted(needed.intersection(file.schema_arrow.names))
    seed = int(shard.token[:16], 16)
    stride = focus_every(shard.source, every)
    start = 0
    for batch in file.iter_batches(columns=columns, batch_size=batch_size, use_threads=False):
        size = len(batch)
        stats["examined"] += size
        rows = np.arange(start, start + size, dtype=np.int64)
        start += size
        z = batch["atomic_numbers"] if cf else encode_symbols(batch["species_at_sites"])
        take = selected(rows, seed, stride, z)
        stats["sampled_out"] += int((~take).sum())
        if not take.any():
            continue
        if not take.all():
            mask = pa.array(take)
            rows = rows[take]
            batch = batch.filter(mask)
            z = pc.filter(z, mask)
        data = colabfit(shard, batch, z) if cf else lematerial(shard, batch, z)
        if shard.source.id == "omol25":
            populations(shard, data, rows, batch, signals, stats)
        out = normalized(shard, rows, data, stats)
        if out is not None:
            yield out
    if start != file.metadata.num_rows:
        raise ValueError(f"Incomplete Parquet read {shard.key}")
