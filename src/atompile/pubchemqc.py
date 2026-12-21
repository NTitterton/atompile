"""PubChemQC S0 calculations from the two MolSSI no-salt 300 subsets.

The source is a top-level array spanning gigabytes. Consume complete records
in bounded buffers. Ignore free-text identifiers and keep scalar units explicit.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from .records import ELEMENT_FOCUS, formula, hash_rows, normalized

METHODS = {"pcq-b3lyp": "B3LYP/6-31G*//PM6", "pcq-pm6": "PM6"}
ALLOWED = {1, 6, 7, 8, 9, 15, 16, 17}
SEED = 928137
FIELDS = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "source_row": pa.int64(),
        "cid": pa.int64(),
        "state": pa.string(),
        "charge_e": pa.int32(),
        "multiplicity": pa.int32(),
        "lowdin_charges_e": pa.list_(pa.float32()),
        "energy_native": pa.float64(),
        "dipole_native": pa.float64(),
        "homo_indices": pa.list_(pa.int32()),
        "homo_native": pa.list_(pa.float64()),
        "lumo_native": pa.list_(pa.float64()),
        "gap_native": pa.list_(pa.float64()),
        "frequencies_cm1": pa.list_(pa.float32()),
        "ir_intensities_native": pa.list_(pa.float32()),
    },
    metadata={
        b"charges_e_in_frame": b"Mulliken",
        b"spectrum": b"HOMO and LUMO in source units, one value per orbital channel",
        b"geometry": b"PM6 optimized, angstrom",
        b"warning": b"Keep native energies separate. No Hartree or eV conversion assumed.",
    },
)


def objects(f, *, chunk=2**20, maximum=2**20):
    """Stream an array of JSON objects with no truncation, tail or trailing comma."""
    decoder = json.JSONDecoder()
    buf = ""
    offset = 0
    state = "open"
    while True:
        buf = buf[offset:].lstrip()
        offset = 0
        part = f.read(chunk)
        end = not part
        buf += part
        while offset < len(buf):
            c = buf[offset]
            if c in " \r\n\t":
                offset += 1
            elif state == "open" and c == "[":
                state = "first"
                offset += 1
            elif state in ("first", "value") and c == "{":
                try:
                    value, stop = decoder.raw_decode(buf, offset)
                except json.JSONDecodeError as err:
                    if end or len(buf) - offset > maximum:
                        raise ValueError("Invalid or too large PubChemQC record") from err
                    break
                if stop - offset > maximum:
                    raise ValueError("PubChemQC object above limit")
                yield value
                state, offset = "separator", stop
            elif state == "separator" and c == ",":
                state = "value"
                offset += 1
            elif state in ("first", "separator") and c == "]":
                state = "closed"
                offset += 1
            else:
                raise ValueError("Malformed PubChemQC array")
        if end:
            if state != "closed":
                raise ValueError("Truncated PubChemQC array")
            return


def cid_range(path):
    parts = re.fullmatch(r"([0-9]{9})-([0-9]{9})\.json", Path(path).name)
    if not parts:
        raise ValueError("Missing PubChemQC ID interval")
    return tuple(map(int, parts.groups()))


def scalar(x):
    return float(x) if type(x) in (int, float) and math.isfinite(x) else None


def vector(values, size):
    if (
        not isinstance(values, list)
        or len(values) != size
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
    ):
        return None
    return values


def charges(values, size, total):
    a = vector(values, size)
    if a is None or abs(math.fsum(a) - total) > 0.03:
        return None
    return a


def orbitals(item):
    """Check index consistency against both the ladder and the scalar summaries."""
    indexes = item.get("homos")
    levels = item.get("orbital-energies")
    if (
        not isinstance(indexes, list)
        or len(indexes) not in (1, 2)
        or not isinstance(levels, list)
        or len(levels) != len(indexes)
    ):
        return {}
    energies = {"homo": [], "lumo": [], "gap": []}
    for spin, i, values in zip(("alpha", "beta"), indexes, levels, strict=False):
        if not isinstance(values, list) or type(i) is not int or not 0 <= i < len(values) - 1:
            return {}
        h, lumo = scalar(values[i]), scalar(values[i + 1])
        if h is None or lumo is None:
            return {}
        for label, value in zip(energies, (h, lumo, lumo - h), strict=True):
            observed = scalar(item.get(f"energy-{spin}-{label}"))
            if observed is None or abs(observed - value) > 1e-4:
                return {}
            energies[label].append(value)
    return {"homo_indices": indexes, **{key + "_native": v for key, v in energies.items()}}


def observation(shard, row, item, stats):
    cid = item["cid"]
    z = item["atomic-numbers"]
    n = len(z)
    xyz = vector(item.get("coordinates"), 3 * n)
    if (
        not 1 <= n <= 512
        or xyz is None
        or n != item.get("atom-count")
        or n != item.get("number-of-atoms")
        or any(type(v) is not int or v not in ALLOWED for v in z)
        or max(map(abs, xyz)) > 1e5
    ):
        stats["invalid_geometry"] += 1
        return None
    q = scalar(item.get("charge"))
    mult = scalar(item.get("multiplicity"))
    if (
        q is None
        or not q.is_integer()
        or abs(q) > 100
        or mult is None
        or not mult.is_integer()
        or not 1 <= mult <= 100
        or item.get("state") != "S0"
    ):
        stats["rejected"] += 1
        return None
    q, mult = int(q), int(mult)
    mulliken = charges(item.get("mulliken-partial-charges"), n, q)
    lowdin = charges(item.get("lowdin-partial-charges"), n, q)
    spect = orbitals(item)
    spectra = None
    intensity = None
    freq = item.get("frequencies")
    if isinstance(freq, list) and len(freq) in (3 * n - 6, 3 * n - 5) and freq:
        spectra = vector(freq, len(freq))
        if spectra:
            intensity = vector(item.get("intensities"), len(freq))
    stats["pcq_mulliken_absent"] += int(mulliken is None)
    stats["pcq_lowdin_absent"] += int(lowdin is None)
    stats["pcq_valid_frontiers"] += int(bool(spect))
    stats["pcq_frequency_records"] += int(spectra is not None)
    source = shard.source.id
    method = METHODS[source]
    signal = dict(
        source=source,
        object=shard.path,
        source_row=row,
        cid=cid,
        state="S0",
        charge_e=q,
        multiplicity=mult,
        energy_native=scalar(item.get("total-energy")),
        dipole_native=scalar(item.get("dipole-moment")),
        lowdin_charges_e=lowdin,
        frequencies_cm1=spectra,
        ir_intensities_native=intensity,
        **spect,
    )
    key = f"pubchem/{cid}/S0"
    frame = dict(
        configuration=key,
        property_id=source + "/" + key,
        series=key,
        formula=formula(z),
        method=f"{method}, Q={q:+d} e, multiplicity={mult}",
        software="PubChemQC",
        atomic_numbers=z,
        positions_angstrom=[xyz[i : i + 3] for i in range(0, 3 * n, 3)],
        cell_angstrom=[[0.0] * 3] * 3,
        pbc=[False] * 3,
        charges_e=mulliken,
    )
    return frame, signal


def read_pubchemqc(shard, path, stats, signals, *, every, batch_size):
    if shard.source.id not in METHODS:
        raise ValueError("Unknown PubChemQC method")
    start, stop = cid_range(shard.path)
    if not 1 <= every <= 10**9 or batch_size < 1:
        raise ValueError("Invalid PubChemQC batch parameters")
    previous = 0
    with path.open(encoding="utf8") as f:
        data = enumerate(objects(f))
        while chunk := list(itertools.islice(data, min(batch_size, 2048))):
            ids = np.asarray([record["cid"] for _, record in chunk], dtype=np.int64)
            if ids[0] < start or ids[-1] > stop or ids[0] <= previous or (np.diff(ids) <= 0).any():
                raise ValueError("Inconsistent PubChemQC ID order or range")
            previous = int(ids[-1])
            # The two methods have different shard boundaries. Sample by compound
            # identity to preserve the comparison, independent of those boundaries.
            keep = hash_rows(ids, SEED) % every == 0
            raw = []
            side = []
            rows = []
            stats["examined"] += len(chunk)
            for (row, item), take in zip(chunk, keep, strict=True):
                z = item.get("atomic-numbers")
                if not isinstance(z, list) or not z:
                    stats["invalid_geometry"] += 1
                    continue
                if not take and any(v not in ELEMENT_FOCUS for v in z):
                    stats["sampled_out"] += 1
                    continue
                observation_pair = observation(shard, row, item, stats)
                if observation_pair is None:
                    continue
                frame, signal = observation_pair
                raw.append(frame)
                side.append(signal)
                rows.append(row)
            if rows:
                arrays = {name: [row[name] for row in raw] for name in raw[0]}
                batch = normalized(shard, rows, arrays, stats)
                if batch is None or len(batch) != len(side):
                    raise ValueError("PubChemQC frame and orbital alignment changed")
                signals.extend(side)
                yield batch


def flex_prompt(frame, signal, rng):
    """Predict a band of the lowest reported PM6 vibration from a small geometry."""
    from .records import SYMBOLS
    from .tasks import brief, random_axes

    freq = signal["frequencies_cm1"]
    if not freq or frame["source"] != "pcq-pm6" or signal["state"] != "S0":
        return None
    z = np.asarray(frame["atomic_numbers"])
    core = np.flatnonzero(z != 1)
    if not 2 <= len(core) <= 20 or len(z) > 72:
        return None
    value = min(freq)
    edges = np.asarray([0.0, 50.0, 100.0, 200.0])
    if np.abs(edges - value).min() < 2.0:
        return None
    pos = np.asarray(frame["positions_angstrom"])
    hydrogens = pos[z == 1]
    distances = np.linalg.norm(hydrogens[:, None] - pos[core][None], axis=-1)
    if len(hydrogens) and np.any(distances.min(axis=1) > 1.8):
        return None
    counts = np.bincount(distances.argmin(axis=1), minlength=len(core))
    xyz = (pos[core] - pos[core].mean(axis=0)) @ random_axes(rng)
    sites = []
    for atom, h, point in zip(z[core], counts, xyz, strict=True):
        coords = " ".join(f"{a if abs(a) >= 0.0005 else 0.0:.3f}" for a in point)
        sites.append(f"{SYMBOLS[atom]} {int(h)} {coords}")
    header = (
        f"Estimate the lowest reported vibrational wavenumber in cm⁻¹ ({frame['method']}). "
        "Rows give element, count of nearest-assigned hydrogen atoms, then xyz in Å."
    )
    return brief(
        "vibration",
        frame,
        header + "\n" + "\n".join(sites),
        ("negative", "0–50", "50–100", "100–200", "over 200"),
        int(np.searchsorted(edges, value)),
        minimum_cm1=float(value),
        cid=signal["cid"],
    )


def electronic_prompt(row, signal, rng):
    if row["source_row"] != signal["source_row"] or row["source"] != signal["source"]:
        raise ValueError("PubChemQC frame and spectrum mismatch")
    if row["source"] == "pcq-pm6":
        return flex_prompt(row, signal, rng)
    # For these B3LYP records, the frame stores Mulliken and the side
    # table has Löwdin. The OMol population task expects the opposite.
    from .population import contrast

    return contrast(
        {**row, "charges_e": signal["lowdin_charges_e"]},
        {"mulliken_charges_e": row["charges_e"]},
        rng,
    )
