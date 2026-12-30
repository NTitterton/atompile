"""Validate joined gear, plan, load and atomic-state rows for follow-up studies."""

from __future__ import annotations

import hashlib
import json

from . import guide, tables
from . import limit_states as st
from .shim_results import rows
from .snapshot import Snapshot

valid = st.a.signals.warm_rim.valid_hex


def snapshot(root, name, sha256, counts, limits):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(name, {}).get("manifest")
    if not valid(sha256):
        raise ValueError(f"Supply a trusted {name} manifest")
    db = Snapshot(root, sha256=sha256)
    received = {k: v for k, v in db.counts.items() if k != "states"}
    states = db.counts.get("states", {})
    if (
        received != counts
        or set(states) != set(limits)
        or any(type(n) is not int or not 1 <= n <= limits[k] for k, n in states.items())
    ):
        raise ValueError("Wrong trial or state inventory")
    return db


def documents(db, expected):
    """Bind keys to the original bytes, preserving the declared document order."""
    docs, pins = {}, {}
    for row in rows(db, "plans", "settings"):
        k = row["name"]
        digest = hashlib.sha256(row["content"].encode()).hexdigest()
        if k in docs or digest != row["sha256"]:
            raise ValueError("Duplicate or changed document")
        docs[k] = json.loads(row["content"])
        pins[k] = digest
    if tuple(docs) != tuple(expected):
        raise ValueError("Incomplete or reordered plans")
    return docs, pins


def trials(db, study, levels, gears, per_trial):
    """Iterate in level then physical order. Each trial owns a contiguous state slice."""
    it = iter(rows(db, "trials", study))
    offset = 0
    names = sorted(gears)
    if not names or len(set(names)) != len(names) or not levels or len(set(levels)) != len(levels):
        raise ValueError("Ambiguous trial inventory")
    for level in levels:
        for key in names:
            r = next(it, None)
            if (
                r is None
                or (r["study"], r["level"], r["gear"]) != (study, level, key)
                or r["first_state"] != offset
                or type(r["saved"]) is not int
                or not 0 <= r["saved"] <= per_trial
                or not valid(r["drawing"])
                or r["pair_mDa"] != gears[key]
            ):
                raise ValueError("Missing trial or wrong state offset, mass or drawing")
            raw = json.loads(r["record_json"])
            if raw["name"] != key or raw.get("level") != level:
                raise ValueError("Changed trial label")
            offset += r["saved"]
            yield r
    if next(it, None) is not None or offset != db.counts["states"][study]:
        raise ValueError("Unexpected trials or trailing states")


def slice_rows(db, item):
    if item["saved"]:
        for chunk in db.batches(
            "states", item["study"], offset=item["first_state"], take=item["saved"]
        ):
            yield from chunk.to_pylist()


def endpoints(db, item, profile, stock=None):
    """Reuse the exact earlier fixture and force checks with new trial offsets."""
    if profile not in ("paths", "service"):
        raise ValueError("Select a compatible fixture")
    rotor = (stock if stock is not None else st.inventory(db))[item["gear"]]
    yield from st.checked({**item, "study": profile}, rotor, slice_rows(db, item))


def loads(db, study, expected):
    it = iter(rows(db, "loads", study))
    for wanted in expected:
        if next(it, None) != wanted:
            raise ValueError("Release or signed torque decision changed")
    if next(it, None) is not None:
        raise ValueError("Unclaimed signed measurement")


def root(name):
    return tables.DEFAULT / name
