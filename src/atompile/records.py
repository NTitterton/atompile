"""Shared, source-addressed atom frames, in eV and Å. No inferred labels."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

SYMBOLS = [
    "X",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
]
NUMBERS = {v: k for k, v in enumerate(SYMBOLS) if k}
FLOATS = pa.list_(pa.float32())
VECTORS = pa.list_(FLOATS)
SCHEMA = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "source_row": pa.int64(),
        "configuration": pa.string(),
        "property_id": pa.string(),
        "series": pa.string(),
        "step": pa.int32(),
        "method": pa.string(),
        "software": pa.string(),
        "formula": pa.string(),
        "n_atoms": pa.int32(),
        "atomic_numbers": pa.list_(pa.int16()),
        "positions_angstrom": VECTORS,
        "cell_angstrom": VECTORS,
        "pbc": pa.list_(pa.bool_()),
        "energy_ev": pa.float64(),
        "forces_ev_a": VECTORS,
        "max_force_ev_a": pa.float32(),
        # Stress sign and normalization depend on the source. Preserve its convention.
        "stress_native": VECTORS,
        "stress_convention": pa.string(),
        "charges_e": FLOATS,
        "site_tags": pa.list_(pa.int16()),
        "movable": pa.list_(pa.bool_()),
    },
    metadata={b"atompile": b"frame-v1"},
)

# The data retain the native system ID when known. The SFT builder separately enforces splits.
ESSENTIAL = (
    "configuration",
    "method",
    "atomic_numbers",
    "positions_angstrom",
    "cell_angstrom",
    "pbc",
)
ELEMENT_FOCUS = (1, 5, 6, 7, 14, 32)
ALL_FAMILIES = {"carbon", "solids", "lattice", "electrons"}


def formula(z):
    counts = Counter(SYMBOLS[i] for i in z)
    order = sorted(counts)
    if "C" in counts:
        order = [s for s in ("C", "H") if s in counts] + [s for s in order if s not in {"C", "H"}]
    return "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)


def lens(arr):
    return pc.fill_null(pc.list_value_length(arr), 0).to_numpy().astype(np.int64, copy=False)


def exact_shape(arr, count):
    """Check each row is count × 3. The outer list can contain empty entries."""
    actual = lens(arr)
    if np.any(actual != count):
        return False
    components = pc.list_flatten(arr)
    return bool(np.all(lens(components) == 3)) and pc.list_flatten(components).null_count == 0


def as_numpy(arr):
    return arr.to_numpy(zero_copy_only=False)


def hash_rows(index, seed):
    """SplitMix64 on source ordinals. Independent of Arrow batch and worker order."""
    x = np.array(index, dtype=np.uint64) + np.uint64(seed)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def grouped(values, lengths):
    """Sum arbitrary site values per frame, including zero-length frames."""
    p = np.r_[0, np.cumsum(lengths)]
    cumulative = np.r_[0, np.cumsum(values)]
    return np.diff(cumulative[p])


def selected(rows, seed, every, atomic_numbers=None):
    """Take all target element systems plus a fixed fraction of other structures."""
    if not 1 <= every <= 10**9:
        raise ValueError("Sampling interval must be in [1, 1e9]")
    if every == 1:
        return np.ones(len(rows), dtype=bool)
    keep = hash_rows(rows, seed) % every == 0
    if atomic_numbers is not None:
        flat = as_numpy(pc.list_flatten(atomic_numbers))
        other = ~np.isin(flat, ELEMENT_FOCUS)
        keep |= (grouped(other, lens(atomic_numbers)) == 0) & (lens(atomic_numbers) > 0)
    return keep


def focus_every(source, every):
    return (
        1
        if source.family in ALL_FAMILIES or source.reader == "density" or source.role == "audit"
        else every
    )


def filled(value, size, dtype=None):
    return pa.repeat(pa.scalar(value, type=dtype or pa.string()), size)


def normalized(shard, rows, raw, stats):
    """Normalize a vectorized batch and reject malformed geometries before they can train."""
    n = len(rows)
    if n == 0:
        return None
    arrays = {
        "source": filled(shard.source.id, n),
        "object": filled(shard.path, n),
        "source_row": pa.array(rows, type=pa.int64()),
    }
    for name, arr in raw.items():
        if name not in SCHEMA.names:
            raise ValueError(f"Unknown field {name}")
        dtype = SCHEMA.field(name).type
        if isinstance(arr, pa.Array):
            arr = arr.cast(dtype)
        elif isinstance(arr, str):
            arr = filled(arr, n, dtype)
        else:
            arr = pa.array(arr, type=dtype)
        if len(arr) != n:
            raise ValueError(f"Batch length mismatch for {name}")
        arrays[name] = arr
    for k in ESSENTIAL:
        if k not in arrays:
            raise ValueError(f"Required input {k} absent")
    z = arrays["atomic_numbers"]
    sizes = lens(z)
    if "n_atoms" in arrays and not np.array_equal(as_numpy(arrays["n_atoms"]), sizes):
        raise ValueError("Atomic count disagrees with atomic numbers")
    arrays["n_atoms"] = pa.array(sizes, type=pa.int32())
    if not exact_shape(arrays["positions_angstrom"], sizes):
        raise ValueError("Ragged atom positions")
    if not exact_shape(arrays["cell_angstrom"], 3) or not np.all(lens(arrays["pbc"]) == 3):
        raise ValueError("Malformed cell or periodicity")
    pbc = pc.list_flatten(arrays["pbc"])
    if pbc.null_count:
        raise ValueError("Unknown periodicity")
    flags = as_numpy(pbc).reshape(-1, 3)
    cell = as_numpy(pc.list_flatten(pc.list_flatten(arrays["cell_angstrom"]))).reshape(n, 3, 3)
    xyz = as_numpy(pc.list_flatten(pc.list_flatten(arrays["positions_angstrom"]))).reshape(-1, 3)
    numbers = as_numpy(pc.list_flatten(z))
    bad_site = (
        (~np.isfinite(numbers))
        | (numbers < 1)
        | (numbers >= len(SYMBOLS))
        | ~np.isfinite(xyz).all(1)
    )
    valid = (sizes > 0) & (grouped(bad_site, sizes) == 0) & np.isfinite(cell).all((1, 2))
    periodic_length = np.linalg.norm(cell, axis=2)
    valid &= ~np.any(flags & (periodic_length <= 1e-6), axis=1)
    fully = flags.all(axis=1) & valid
    valid[fully] &= np.abs(np.linalg.det(cell[fully].astype("float64"))) > 1e-8
    for field in ("forces_ev_a", "stress_native", "charges_e", "movable", "site_tags"):
        if field not in arrays:
            continue
        arr = arrays[field]
        lengths = lens(arr)
        expected = 3 if field == "stress_native" else sizes
        if not ((lengths == 0) | (lengths == expected)).all():
            raise ValueError(f"Mismatched shape for {field}")
        has = lengths > 0
        values = pc.list_flatten(arr)
        if field in ("forces_ev_a", "stress_native"):
            if not exact_shape(arr, lengths):
                raise ValueError(f"Bad vector in {field}")
            vectors = as_numpy(pc.list_flatten(values)).reshape(-1, 3)
            has &= grouped(~np.isfinite(vectors).all(1), lengths) == 0
            if field == "forces_ev_a" and len(vectors):
                starts = np.r_[0, np.cumsum(lengths)[:-1]]
                fmax = np.zeros(n, dtype=np.float32)
                norms = np.linalg.norm(vectors, axis=1)
                fmax[lengths > 0] = np.maximum.reduceat(norms, starts[lengths > 0])
                arrays["max_force_ev_a"] = pa.array(fmax, mask=~has)
        elif values.null_count or field == "charges_e":
            elements = (
                as_numpy(pc.is_valid(values))
                if field != "charges_e"
                else np.isfinite(as_numpy(values))
            )
            has &= grouped(~elements, lengths) == 0
        if not has.all():
            arrays[field] = pc.if_else(pa.array(has), arr, pa.scalar(None, arr.type))
        stats[f"with_{field}"] += int((has & valid).sum())
    if "energy_ev" in arrays:
        arr = arrays["energy_ev"]
        good = pc.is_finite(arr)
        arrays["energy_ev"] = pc.if_else(good, arr, None)
        stats["with_energy_ev"] += int((as_numpy(pc.fill_null(good, False)) & valid).sum())
    stats["invalid_geometry"] += int((~valid).sum())
    stats["frames"] += int(valid.sum())
    stats["atoms"] += int(sizes[valid].sum())
    if not valid.any():
        return None
    out = pa.RecordBatch.from_arrays(
        [
            arrays[key] if key in arrays else pa.nulls(n, type=SCHEMA.field(key).type)
            for key in SCHEMA.names
        ],
        schema=SCHEMA,
    )
    return out if valid.all() else out.filter(pa.array(valid))
