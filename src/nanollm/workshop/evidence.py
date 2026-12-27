"""Lossless JSON evidence for the repair league and the two held-out comparisons.

Restore only expected addresses. No model weights, hidden states, optimizer
buffers, engine caches or third-party completions enter this transport.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json

import pyarrow as pa

from nanollm.gears.tournament import fingerprint
from nanollm.rival import repair

from . import assess, contest

SCHEMA = pa.schema(dict(study=pa.string(), file=pa.string(), sha256=pa.string(), raw=pa.binary()))
LIMIT = 4_000_000


def addresses():
    """Return expected study, relative path, and whether the receipt can be absent."""
    yield "fit", "league/origin.json", False
    yield "fit", "league/league.json", False
    yield "fit", "supervised/supervised.json", False
    yield "fit", "supervised/recipe.json", False
    for step in range(contest.cfg()["rounds"]):
        base = f"league/round-{step:03}/"
        for key in ("opening.json.gz", "proposal.json.gz", "answers.json.gz", "commit.json"):
            yield "fit", base + key, False
    for batch in assess.batches():
        base = f"choices/batch-{batch[0]:03}/"
        for key in ("session.json.gz", "initial.json.gz"):
            yield "evaluation", base + key, False
        for step in range(repair.N_STEPS):
            yield "evaluation", base + f"answers-{step}.json.gz", False
            yield "evaluation", base + f"edits-{step}.json.gz", False
    for i in range(assess.cfg()["sessions"]):
        for panel in repair.plan()["test"]["panels"]:
            for key in ("origin.json.gz", "trials.json.gz"):
                yield "evaluation", f"{panel}/session-{i:03}/{key}", False
    for i in range(repair.size()):
        base = f"fit/session-{i:03}/"
        for key in ("origin.json.gz", "initial.json.gz"):
            yield "controls", base + key, False
        for label in repair.plan()["arms"]:
            for step in range(repair.N_STEPS):
                if label in repair.LANGUAGE:
                    yield "controls", base + f"{label}-{step}.answer.json.gz", False
                # The original launch is reused for a hold.
                yield "controls", base + f"{label}-{step}.trial.json.gz", True
        for panel in repair.plan()["test"]["panels"]:
            yield "controls", f"{panel}/session-{i:03}.json.gz", False


def verify_bytes(key, data):
    if not data or len(data) > LIMIT:
        raise ValueError("Empty or oversized repair evidence")
    if key.endswith(".json.gz"):
        with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as reader:
            text = reader.read(LIMIT + 1)
        if len(text) > LIMIT:
            raise ValueError("Oversized compressed repair record")
        decoded = json.loads(text)
        if set(decoded) != {"sha256", "data"} or decoded["sha256"] != fingerprint(decoded["data"]):
            raise ValueError("Invalid repair record digest")
        value = decoded["data"]
    elif key.endswith(".json"):
        value = json.loads(data)
    else:
        raise ValueError("Expected a JSON measurement or receipt")
    if not isinstance(value, dict):
        raise ValueError("Expected a structured repair record")
    if key.endswith(".answer.json.gz"):
        if set(value) != {"answer", "request"} or len(value["request"]) != 64:
            raise ValueError("Unrecognized control receipt")
        repair.validate(value["answer"])
    return hashlib.sha256(data).hexdigest()


def locations(root, other):
    return dict(fit=root, evaluation=root / "evaluation", controls=other)


def gather(root, other):
    return collect(locations(root, other), addresses())


def collect(folders, records):
    """Collect only the explicitly enumerated JSON observations."""
    rows = []
    for name, key, optional in records:
        path = folders[name] / key
        if optional and not path.exists() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
            raise ValueError("Unexpected repair evidence file")
        data = path.read_bytes()
        rows.append(dict(study=name, file=key, sha256=verify_bytes(key, data), raw=data))
    return pa.Table.from_pylist(rows, schema=SCHEMA)


def recover(table, root, other):
    restore(table, locations(root, other), addresses())


def restore(table, folders, records):
    """Never construct an output path from an untrusted table value."""
    if any(p.exists() or p.is_symlink() for p in folders.values()):
        raise FileExistsError("Restore evidence into fresh directories")
    if table.schema != SCHEMA:
        raise ValueError("Unknown evidence format")
    wanted = {(name, key): optional for name, key, optional in records}
    path_map = {k: folders[k[0]] / k[1] for k in wanted}
    for batch in table.to_batches(max_chunksize=16):
        for row in batch.to_pylist():
            k = (row["study"], row["file"])
            if k not in wanted or verify_bytes(k[1], row["raw"]) != row["sha256"]:
                raise ValueError("Unexpected, duplicate or changed repair record")
            wanted.pop(k)
            path = path_map[k]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(row["raw"])
    if not all(wanted.values()):
        raise ValueError("Missing repair receipts")
