"""Retain the electronic state of selected OMol25 frames and independent charge schemes."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow as pa

POPULATION = pa.schema(
    {
        "source": pa.string(),
        "object": pa.string(),
        "source_row": pa.int64(),
        "subset": pa.string(),
        "basis": pa.string(),
        "total_charge_e": pa.int32(),
        "spin_native": pa.int32(),
        "unrestricted": pa.bool_(),
        "electrons": pa.int32(),
        "ecp_electrons": pa.int32(),
        "lowdin_sum_e": pa.float64(),
        "mulliken_charges_e": pa.list_(pa.float64()),
    },
    metadata={b"charges_e_in_frame": b"Lowdin"},
)


def state_values(meta, nsites):
    n = int(meta["num_atoms"])
    charge = int(meta["charge"])
    spin = int(meta["spin"])
    if n != nsites or n <= 0 or charge != meta["charge"] or spin != meta["spin"]:
        raise ValueError("Inconsistent OMol25 state")
    valid = {}
    for method in ("lowdin", "mulliken"):
        values = meta.get(method + "_charges")
        if values is not None and (
            len(values) != n
            or any(v is None or not math.isfinite(v) for v in values)
            or abs(math.fsum(values) - charge) > 0.05
        ):
            values = None
        valid[method] = values
    return charge, spin, valid["lowdin"], valid["mulliken"]


def populations(shard, data, rows, batch, signals, stats):
    charges, methods = [], []
    for i, r in enumerate(rows):
        payload = batch["property_metadata"][i].as_py()
        if not isinstance(payload, str) or len(payload) > 2**20:
            raise ValueError("Bad OMol25 metadata")
        meta = json.loads(payload)
        charge, spin, lowdin, mulliken = state_values(meta, batch["nsites"][i].as_py())
        subset, basis = meta["data_id"], meta["basis_set"]
        if not basis or not subset:
            raise ValueError("Missing state provenance")
        if lowdin is None or mulliken is None:
            stats["missing_population_pair"] += 1
        charges.append(lowdin)
        tag = batch["method"][i].as_py()
        methods.append(f"{tag}/{basis}, Q={charge:+d} e, spin field {spin}")
        signals.append(
            dict(
                source=shard.source.id,
                object=shard.path,
                source_row=int(r),
                subset=subset,
                basis=basis,
                total_charge_e=charge,
                spin_native=spin,
                unrestricted=bool(meta["unrestricted"]),
                electrons=meta["num_electrons"],
                ecp_electrons=meta["num_ecp_electrons"],
                lowdin_sum_e=math.fsum(lowdin) if lowdin is not None else None,
                mulliken_charges_e=mulliken,
            )
        )
    data.update(charges_e=charges, method=methods)


def contrast(row, signal, rng):
    """Choose a comparison agreed on by both population analyses."""
    from .records import SYMBOLS
    from .tasks import brief, neighbors

    if row["charges_e"] is None or signal["mulliken_charges_e"] is None or row["n_atoms"] < 2:
        return None
    sites = row["atomic_numbers"]
    q = np.asarray(row["charges_e"])
    m = np.asarray(signal["mulliken_charges_e"])
    for _ in range(10):
        a, b = rng.choice(len(q), 2, replace=False)
        gap, other = q[a] - q[b], m[a] - m[b]
        if gap * other <= 0 or min(abs(gap), abs(other)) < 0.06:
            continue
        options = []
        for j in (a, b):
            local = neighbors(row, j, limit=5)
            if not local:
                return None
            atoms, _, distances = local
            text = " ".join(
                f"{SYMBOLS[sites[k]]} {r:.2f}" for k, r in zip(atoms, distances, strict=True)
            )
            options.append(f"{SYMBOLS[sites[j]]} near {text}")
        if options[0] == options[1]:
            continue
        return brief(
            "population",
            row,
            f"Which site has the more positive Löwdin charge ({row['method']})? Neighbor distances in Å.",
            options,
            int(gap < 0),
            sites=[int(a), int(b)],
            lowdin_e=q[[a, b]].tolist(),
            mulliken_e=m[[a, b]].tolist(),
        )
    return None
