"""Match PubChemQC measurements by physical identity across different shard boundaries."""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .catalog import Catalog, Shard
from .fetch import atomic_json, digest
from .pubchemqc import cid_range
from .tasks import composition, split_for

SCHEMA = pa.schema(
    {
        "cid": pa.int64(),
        "group": pa.string(),
        "split": pa.string(),
        "b3lyp_object": pa.string(),
        "b3lyp_row": pa.int64(),
        "pm6_object": pa.string(),
        "pm6_row": pa.int64(),
        "n_atoms": pa.int32(),
        "charge_e": pa.int32(),
        "multiplicity": pa.int32(),
        "max_offset_angstrom": pa.float64(),
        "mulliken_mae_e": pa.float32(),
        "mulliken_rmse_e": pa.float32(),
        "max_abs_charge_difference_e": pa.float32(),
        "b3lyp_gap_native": pa.list_(pa.float64()),
        "pm6_gap_native": pa.list_(pa.float64()),
        "lowest_pm6_cm1": pa.float32(),
    },
    metadata={
        b"source": b"PubChemQC pcq-pm6 and pcq-b3lyp, S0",
        b"identity": b"same ID, elements in order, charge, multiplicity and each position within 0.001 A",
        b"charges": b"Mulliken per-atom differences in elementary charge units",
    },
)


@dataclass
class Measurement:
    shard: Shard
    frames: pa.Table
    labels: pa.Table
    ids: np.ndarray
    hashes: dict

    @classmethod
    def read(cls, source, data, work):
        key = source.token[:16]
        folder = source.source.id
        log = work / folder / (key + ".json")
        report = json.loads(log.read_bytes())
        frame = data / "frames" / folder / (key + ".parquet")
        orbitals = data / "orbitals" / folder / frame.name
        if (
            not report["full_object"]
            or source.token != report["token"]
            or source.size != report["input_bytes"]
            or "sha256:" + report["input_sha256"] != source.checksum
            or report["output_sha256"] != digest(frame)
            or report["signal"]["sha256"] != digest(orbitals)
        ):
            raise ValueError("Inconsistent PubChemQC receipts")
        frames = pq.read_table(
            frame, columns=["source_row", "atomic_numbers", "positions_angstrom", "charges_e"]
        )
        labels = pq.read_table(
            orbitals,
            columns=[
                "source_row",
                "cid",
                "charge_e",
                "multiplicity",
                "state",
                "gap_native",
                "frequencies_cm1",
            ],
        )
        ids = labels["cid"].to_numpy()
        if (
            not frames["source_row"].equals(labels["source_row"])
            or not np.all(np.diff(ids) > 0)
            or not np.all(labels["state"].to_numpy() == "S0")
        ):
            raise ValueError("Misaligned atomic and orbital observations")
        return cls(
            source,
            frames,
            labels,
            ids,
            {
                str(frame.relative_to(data)): report["output_sha256"],
                str(orbitals.relative_to(data)): report["signal"]["sha256"],
            },
        )

    def rows(self, positions):
        frames = self.frames.take(positions).to_pylist()
        labels = self.labels.take(positions).to_pylist()
        for row, signal in zip(frames, labels, strict=True):
            yield row | signal


def compare(a, b, left, right, counts):
    if a["cid"] != b["cid"]:
        raise ValueError("Wrong ID in PubChemQC join")
    if (a["charge_e"], a["multiplicity"]) != (b["charge_e"], b["multiplicity"]):
        counts["different_states"] += 1
        return None
    z = a["atomic_numbers"]
    if z != b["atomic_numbers"]:
        counts["different_elements_or_order"] += 1
        return None
    delta = np.asarray(a["positions_angstrom"], dtype=float) - b["positions_angstrom"]
    error = float(np.linalg.norm(delta, axis=1).max())
    if not 0 <= error <= 0.001:
        counts["different_positions"] += 1
        return None
    group = composition(z)
    stats = {}
    if a["charges_e"] is not None and b["charges_e"] is not None:
        diff = np.abs(np.asarray(a["charges_e"]) - b["charges_e"])
        if diff.shape != (len(z),) or not np.isfinite(diff).all():
            raise ValueError("Invalid atomic populations")
        stats.update(
            mulliken_mae_e=float(diff.mean()),
            mulliken_rmse_e=float(np.sqrt((diff * diff).mean())),
            max_abs_charge_difference_e=float(diff.max()),
        )
        counts["both_charges"] += 1
    counts["accepted"] += 1
    counts["sites"] += len(z)
    return dict(
        cid=a["cid"],
        group=group,
        split=split_for(group),
        b3lyp_object=left,
        pm6_object=right,
        b3lyp_row=a["source_row"],
        pm6_row=b["source_row"],
        n_atoms=len(z),
        charge_e=a["charge_e"],
        multiplicity=a["multiplicity"],
        max_offset_angstrom=error,
        b3lyp_gap_native=a["gap_native"],
        pm6_gap_native=b["gap_native"],
        lowest_pm6_cm1=min(b["frequencies_cm1"]) if b["frequencies_cm1"] else None,
        **stats,
    )


def overlap(left, right):
    a, b = cid_range(left.path)
    c, d = cid_range(right.path)
    return max(a, c) <= min(b, d)


def join_one(left, partners, load):
    first = load(left)
    ids = set()
    accepted = []
    counts = Counter(b3lyp_records=len(first.ids))
    hashes = first.hashes.copy()
    for right in partners:
        if not overlap(left, right):
            continue
        other = load(right)
        hashes.update(other.hashes)
        both, ia, ib = np.intersect1d(first.ids, other.ids, return_indices=True, assume_unique=True)
        if any(i in ids for i in both):
            raise ValueError("The same compound occurs in multiple PM6 shards")
        ids.update(both)
        counts["same_id"] += len(both)
        for start in range(0, len(both), 2048):
            a = first.rows(ia[start : start + 2048])
            b = other.rows(ib[start : start + 2048])
            for r1, r2 in zip(a, b, strict=True):
                record = compare(r1, r2, left.path, right.path, counts)
                if record is not None:
                    accepted.append(record)
    counts["without_pm6_match"] += len(first.ids) - len(ids)
    if counts["same_id"] != sum(
        counts[k]
        for k in (
            "accepted",
            "different_states",
            "different_elements_or_order",
            "different_positions",
        )
    ):
        raise ValueError("Pair accounting error")
    return accepted, counts, hashes


def link(data, work, dest, *, first=None):
    catalog = Catalog.load()

    def ready(name):
        chosen = []
        for shard in catalog.select([name], first=first):
            if (work / name / (shard.token[:16] + ".json")).exists():
                chosen.append(shard)
        for left, right in zip(chosen, chosen[1:], strict=False):
            if overlap(left, right):
                raise ValueError("Overlapping CID ranges within a method")
        return chosen

    a, b = ready("pcq-b3lyp"), ready("pcq-pm6")
    if not a or not b:
        raise ValueError("Need both PubChemQC methods")
    dest.mkdir(parents=True, exist_ok=True)

    @lru_cache(maxsize=5)
    def read(shard):
        return Measurement.read(shard, data, work)

    totals = Counter()
    output = {}
    seen = set()
    paired_charge_abs = 0.0
    largest = 0.0
    for i, left in enumerate(a, 1):
        matched, stats, files = join_one(left, b, read)
        totals.update(stats)
        if matched:
            counts = Counter()
            for row in matched:
                counts[row["split"]] += 1
                largest = max(largest, row["max_offset_angstrom"])
                paired_charge_abs += row.get("mulliken_mae_e", 0.0)
            for split in counts:
                relative = split + "/" + left.token[:16] + ".parquet"
                path = dest / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                members = [r for r in matched if r["split"] == split]
                pq.write_table(
                    pa.Table.from_pylist(members, schema=SCHEMA), tmp, compression="zstd"
                )
                tmp.replace(path)
                output[relative] = dict(rows=len(members), sha256=digest(path), inputs=files)
                seen.add(relative)
        print(f"[{i}/{len(a)}] {left.path} {len(matched):,} matches", flush=True)
    if {str(p.relative_to(dest)) for p in dest.glob("*/*.parquet")} != seen:
        raise ValueError("Stale pair comparison files")
    if not totals["accepted"]:
        raise ValueError("No verified method pairs")
    summary = dict(
        b3lyp_shards=len(a),
        pm6_shards=len(b),
        counts=dict(totals),
        largest_offset_angstrom=largest,
        mean_molecular_mulliken_mae_e=paired_charge_abs / max(totals["both_charges"], 1),
        files=output,
    )
    atomic_json(dest / "manifest.json", summary)
    return {k: v for k, v in summary.items() if k != "files"}
