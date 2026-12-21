"""Select or exclude published sites at most 0.5 Å apart, without rewriting a snapshot."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from .fetch import digest

GEOMETRY = "geometry_sha256"
CLOSE = "close-pairs.csv.gz"
QUESTIONS = "close-questions.csv.gz"
BLOCKS = "close-blocks.csv.gz"


class PairReview:
    """Use with a pinned Snapshot and its matching reports.

    Apply to batches from the *same* snapshot. The frames selector expects output
    of frame_batches, which includes the ordered geometry ID. Matched Science
    questions move as complete blocks, including unflagged members of a block.
    """

    def __init__(self, snapshot, reports):
        folder = Path(reports)
        meta = json.loads((folder / "close-pairs.json").read_bytes())
        identity = snapshot.sha256
        if meta["cutoff_angstrom"] != 0.5:
            raise ValueError("Changed review cutoff")
        if identity == meta["parent"]:
            tables = {
                "frames": GEOMETRY,
                "geometry_index": GEOMETRY,
                "science_examples": "science_examples",
                "tasks_aligned": "tasks_aligned",
                "force_local": "force_local",
                "force_frames": "force_local",
            }
        elif identity == meta["carbon_sha256"]:
            tables = {"carbon_forces": GEOMETRY}
        elif identity == meta["sft_sha256"]:
            tables = {"science": "tasks_aligned", "local_forces": "force_local"}
        elif identity == meta["matched"]:
            tables = {k: "matched" for k in ("matched_keys", "matched_questions", "supervised")}
        else:
            raise ValueError("No close-pair review for this snapshot")

        def read(file):
            path = folder / file
            if digest(path) != meta["files"][file]:
                raise ValueError("Different close-pair table")
            with gzip.open(path, "rt", encoding="utf8", newline="") as stream:
                yield from csv.DictReader(stream)

        ids = defaultdict(set)
        for row in read(CLOSE):
            ids[GEOMETRY].add(row[GEOMETRY])
        if len(ids[GEOMETRY]) != meta["geometries"]:
            raise ValueError("Missing close geometries")
        for row in read(QUESTIONS):
            if any(s not in ids[GEOMETRY] for s in row["geometry"].split()):
                raise ValueError("Question has no matching geometry")
            ids[row["config"]].add(row["id"])
        for name, parts in meta["questions"].items():
            if len(ids[name]) != sum(v["flagged"] for v in parts.values()):
                raise ValueError("Incomplete question flags")
        members = set()
        for row in read(BLOCKS):
            ids["matched"].add(row["id"])
            if int(row["direct"]):
                members.add(row["id"])
        if members != ids["matched_keys"] or len(ids["matched"]) != sum(
            v["questions"] for v in meta["matched_groups"].values()
        ):
            raise ValueError("Incomplete matched blocks")
        self.tables = tables
        self.ids = {
            key: pa.array(sorted(ids[key]), type=pa.string()) for key in set(tables.values())
        }
        self.snapshot = identity

    def flags(self, batch, config):
        """True indicates a row to inspect, including its block if applicable."""
        if config not in self.tables:
            raise ValueError("This table was not included in the review")
        name = self.tables[config]
        field = GEOMETRY if name == GEOMETRY else "id"
        if field not in batch.schema.names or batch[field].null_count:
            raise ValueError(f"Include {field} in the batch")
        return pc.is_in(batch[field], value_set=self.ids[name])

    def exclude(self, batch, config):
        """Return an Arrow batch in the original order, possibly with no rows."""
        return batch.filter(pc.invert(self.flags(batch, config)))
