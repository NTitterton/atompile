"""Describe v1 tables, splits and physical storage from the five checked datasets."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from atompile import integrity
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot

# These partition disk space. Several tables can describe the same input or the same trial.
SECTIONS = {
    "Physical structures": "frames",
    "Electronic and vibrational measurements": "density population orbitals phonons method_pairs",
    "Index and label checks": (
        "inventory geometry_index source_comparisons isolated_forces ani_reference "
        "ani_force_order ani_force_labels"
    ),
    "Science questions and examples": (
        "tasks tasks_aligned trial_science continuation_science science_examples "
        "force_local force_cartesian force_frames"
    ),
    "Contact calculations": (
        "interface_fermi interface_forces interface_scans interface_predictions "
        "contacts_local contacts_file contact_steps"
    ),
    "Reference systems and bearings": (
        "cad bearings bearing_retention bearing_drift bearing_drift_frames bearing_drift_parts "
        "classic spin pinion md22 md22_sequence md22_aimnet md22_direction"
    ),
    "Placement and revision": (
        "design gear_fields gear_loads gear_moving gear_cycles gear_retrofits drive_revisions "
        "revision_requests revision_decisions revision_cycles integrated_drives "
        "cycle_filter_choices cycle_filter_trials"
    ),
    "Flexible gears and rigid controls": "mobile_frames mobile_topology mobile_steps rigid_control",
    "Tooth edits and mounting studies": (
        "rotor_edits tooth_study endurance mount_game gear_confirmation surface_rows "
        "row_search row_holdout"
    ),
    "Assembly and program selection": (
        "assembly_parts assembly_prompts assembly_motion assembly_scores assembly_edit_fields "
        "assembly_edits library_prompts library_scores library_games library_motion "
        "powered_prompts powered_scores powered_games powered_motion"
    ),
    "Other drive tests": (
        "idler_motion shaft_motion shaft_loads load_steps motor_response radial_support torque_support"
    ),
    "Large gears and commissioning": (
        "large_cycles large_parts long_drive large_motor reducer_parts reducer_prompts "
        "reducer_motion reducer_scores commission_prompts commission_motion commission_duels"
    ),
}


def sections(configs):
    names = [key for s in SECTIONS.values() for key in s.split()]
    if len(names) != len(set(names)) or set(names) != set(configs):
        raise ValueError(f"Check table groups {set(names) ^ set(configs)}")
    return {name: group for group, s in SECTIONS.items() for name in s.split()}


def inspect(snapshot, table):
    """Count stored Parquet pages by top-level field without decoding data values."""
    config, split = table["config"], table["split"]
    schema = None
    cols = Counter()
    groups = 0
    for key, _, count in snapshot.shards(config, split):
        with pq.ParquetFile(snapshot.root / key) as f:
            current = f.schema_arrow
            if schema is None:
                schema = current
            if (
                not current.equals(schema)
                or len(set(current.names)) != len(current)
                or f.metadata.num_rows != count
            ):
                raise ValueError(f"Inconsistent table {key}")
            for i in range(f.metadata.num_row_groups):
                part = f.metadata.row_group(i)
                groups += 1
                for j in range(part.num_columns):
                    col = part.column(j)
                    name = col.path_in_schema.partition(".")[0]
                    cols[name] += col.total_compressed_size
    if (
        not groups
        or set(cols) != set(schema.names)
        or min(cols.values()) < 0
        or not 0 < sum(cols.values()) <= table["bytes"]
    ):
        raise ValueError(f"Unexpected column metadata in {config}/{split}")
    return dict(
        row_groups=groups, page_bytes=sum(cols.values()), columns=" ".join(schema.names)
    ), cols


def describe(root, index, name):
    info = integrity.verify(root, index=index)
    if info.get("name") != name or info["kind"] != "dataset":
        raise ValueError("Expected a dataset with the indexed name")
    snapshot = Snapshot(root, sha256=info["sha256"])
    assigned = (
        sections(snapshot.counts) if name == "atompile" else dict.fromkeys(snapshot.counts, name)
    )
    fields = defaultdict(Counter)
    groups = defaultdict(Counter)
    rows = []
    for t in snapshot.tables():
        config = t["config"]
        extra, sizes = inspect(snapshot, t)
        fields[config].update(sizes)
        section = assigned[config]
        groups[section].update(splits=1, files=t["shards"], bytes=t["bytes"])
        rows.append(dict(edition=name, section=section, **t, **extra))
    table_files = sum(r["shards"] for r in rows)
    table_bytes = sum(r["bytes"] for r in rows)
    other = [r["bytes"] for r in snapshot.files.values() if "config" not in r]
    other.extend((root / k).stat().st_size for k in ("manifest.json", "README.md"))
    if info["files"] != table_files + len(other) or info["bytes"] != table_bytes + sum(other):
        raise ValueError("Unaccounted bytes")
    for group in assigned.values():
        groups[group]["tables"] += 1
    return dict(
        manifest=info["sha256"],
        files=info["files"],
        bytes=info["bytes"],
        tables=len(snapshot.counts),
        splits=len(rows),
        data_files=table_files,
        data_bytes=table_bytes,
        other_files=len(other),
        other_bytes=sum(other),
        groups=dict(groups),
        column_page_bytes={key: dict(values.most_common()) for key, values in fields.items()},
    ), rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--index", type=Path, default=Path("reports/snapshots.json"))
    p.add_argument("--out", type=Path, required=True, help="Write tables.csv and storage.json here")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.root.resolve()):
        p.error("Keep reports outside the snapshot directories")
    rows = []
    summaries = {}
    for name in ("atompile", *integrity.EDITIONS.values()):
        details, splits = describe(a.root / name, a.index, name)
        if name != "atompile" and (
            json.loads((a.root / name / integrity.RECIPE).read_bytes())["parent"]
            != summaries["atompile"]["manifest"]
        ):
            raise ValueError("Different parent")
        summaries[name] = details
        rows.extend(splits)
        print(name, details["tables"], len(splits), details["bytes"], flush=True)
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / "tables.csv"
    csv_path.write_bytes(buf.getvalue().encode())
    atomic_json(
        a.out / "storage.json",
        dict(index=digest(a.index), csv=digest(csv_path), datasets=summaries),
    )


if __name__ == "__main__":
    main()
