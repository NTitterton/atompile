"""Select exactly the objects of a verified build, always resolving through the source lock."""

from __future__ import annotations

import hashlib
import json

from .catalog import Catalog


def fingerprint(shards):
    return hashlib.sha256("".join(s.token for s in shards).encode("ascii")).hexdigest()


def manifest(catalog, selected):
    keep = set(selected)
    members = [s for s in catalog.shards if s.token in keep]
    if not keep or len(members) != len(keep):
        raise ValueError("Empty selection or unknown source lock")
    include = 2 * len(members) <= len(catalog.shards)
    return dict(
        version="atompile-selection-v1",
        catalog_sha256=fingerprint(catalog.shards),
        selection_sha256=fingerprint(members),
        objects=len(members),
        bytes=sum(s.size for s in members),
        mode="include" if include else "omit",
        keys=[s.key for s in catalog.shards if (s.token in keep) == include],
    )


def from_inventory(catalog, rows, totals):
    wanted = [row["lock_id"] for row in rows if row["status"] in ("verified", "processed")]
    if (
        len(set(wanted)) != len(wanted)
        or totals.get("full_objects", 0) != len(wanted)
        or any((r["status"] in ("verified", "processed")) != bool(r["sha256"]) for r in rows)
        or any(r["status"] not in ("verified", "processed", "missing") for r in rows)
    ):
        raise ValueError("Inconsistent source coverage")
    selection = manifest(catalog, wanted)
    if selection["bytes"] != totals["verified_bytes"]:
        raise ValueError("Selected and verified byte counts disagree")
    return selection


def read(catalog, path):
    content = json.loads(path.read_bytes())
    if not isinstance(content, dict) or content.get("mode") not in ("include", "omit"):
        raise ValueError("Expected an AtomPile selection")
    names = content.get("keys")
    if not isinstance(names, list) or any(type(k) is not str for k in names):
        raise ValueError("Expected a list of object names")
    keys = set(names)
    keep = [s for s in catalog.shards if (s.key in keys) == (content["mode"] == "include")]
    if manifest(catalog, [s.token for s in keep]) != content:
        raise ValueError("Selection does not match this source lock")
    return Catalog(keep)
