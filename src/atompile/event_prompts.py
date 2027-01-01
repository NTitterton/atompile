"""Read prompt-only tables for the nine AtomBench extensions.

The split names use underscores, the CLI event names use hyphens. A group is
an event-local resampling unit. Never count rotations as independent gears.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from atombench import files, transfer

from . import guide, tables
from .practice_tables import records
from .snapshot import Snapshot

NAME = "event-prompts"
DIRECTORY = tables.DEFAULT / NAME
PIN = "dcaebea4f6718693ca6d6e9d8ae41ee6f7a3f94f77ba311d0a9dfc8a18304577"


class Packet(NamedTuple):
    event: str
    role: str
    field: str
    description: str
    count: int
    size: int
    sha256: str


EVENTS = {
    "inspect_design": Packet(
        "inspect-design",
        "designer",
        "move",
        "One integer edit index from 0 to 47",
        2048,
        2177024,
        "87692a77bd2ed5007a04cd2e9b68badfba621dddd1a28aae3709b5429630423b",
    ),
    "inspect_test": Packet(
        "inspect-test",
        "tester",
        "checks",
        "48 start IDs from 0 to 127, one per edit",
        2048,
        2451456,
        "1593cec017b2ee851a873caba30f917c39f68f728aacfe2ffd966659eab7227c",
    ),
    "preserve": Packet(
        "preserve",
        "designer",
        "move",
        "One integer edit index from 0 to 47",
        2048,
        1789952,
        "f5c7954240cdf5dd22352cfd670a074c53717761d79d308387a661ff1ab0d051",
    ),
    "sign_forecast": Packet(
        "sign-forecast",
        "forecaster",
        "probabilities",
        "Eight probabilities from 0 to 1 in the given order",
        784,
        406896,
        "6953d19f1d4753781d7c2a5224426f478967333d5bb80d30953c06af46ae1924",
    ),
    "sign_inspect": Packet(
        "sign-inspect",
        "inspector",
        "weights",
        "Eight nonnegative weights summing to 1 in the given order",
        784,
        462560,
        "a187b46a8001b6fe9d759e4765ed590a6dd828ee47da309893a41931e0ef29c0",
    ),
    "support_load": Packet(
        "support-load",
        "challenge",
        "axes",
        "Four diameter numbers from 0 to 3, or four probability vectors in A through D order",
        640,
        774180,
        "da470677525061ba9d0ced6a30d97f252a7d813271b31d36c0da04a675017267",
    ),
    "support_repair": Packet(
        "support-repair",
        "repair",
        "choice",
        "One letter A through D, or four probabilities in that order",
        640,
        722980,
        "77da19531508028a3e4dffec1e7f0a86fa39169b33ecb7f83a045f7ae539aff9",
    ),
    "torque_bid": Packet(
        "torque-bid",
        "direct",
        "torque_pN_nm",
        "An integer from the listed levels, or 0 to abstain",
        4,
        4548,
        "329d9e4b0a78e7be90adceaac3eec2cd3b707118525944177aabca3f33aa4c71",
    ),
    "torque_forecast": Packet(
        "torque-forecast",
        "forecast",
        "probabilities",
        "Eight probabilities from 0 to 1 in the given order",
        28,
        21392,
        "2436fa42a2d9e2c7dacb554b250c7e515e4cd3bdd696eb1f2b1146c1f4b5472f",
    ),
}
COUNTS = {"questions": {key: desc.count for key, desc in EVENTS.items()}}
COLUMNS = (
    "id",
    "prompt",
    "event",
    "role",
    "position",
    "unit",
    "case_index",
    "view",
    "response",
    "description",
    "prompt_sha256",
)


def definition(split):
    if type(split) is not str or split not in EVENTS:
        raise ValueError("Choose a published question split")
    return EVENTS[split]


def evidence(root=DIRECTORY, *, sha256=None):
    if sha256 is None:
        sha256 = guide.read()["editions"].get(NAME, {}).get("manifest")
    if not isinstance(sha256, str) or not re.fullmatch("[a-f0-9]{64}", sha256):
        raise ValueError("Provide a trusted Event Prompts manifest")
    db = Snapshot(root, sha256=sha256)
    if db.counts != COUNTS:
        raise ValueError("Different event inventory")
    return db


def grouping(split, i):
    e = definition(split)
    if type(i) is not int or not 0 <= i < e.count:
        raise ValueError("Expected a zero-based question position")
    if split.startswith("support_"):
        # Ordered pairs of wheels, with four answer rotations for each side.
        return i // 8, i // 4, i % 4
    if split.startswith("sign_"):
        # Eight signs in four different orders.
        return i // 4, i // 4, i % 4
    if split == "torque_forecast":
        # One question per load and gear. Load varies more slowly.
        return i % 4, i, 0
    return i, i, 0


def fields(split, row, i):
    unit, case, view = grouping(split, i)
    spec = definition(split)
    if (
        type(row) is not dict
        or set(row) != {"id", "prompt"}
        or not all(type(v) is str and v.strip() for v in row.values())
    ):
        raise ValueError("Only an ID and prompt are allowed")
    return dict(
        **row,
        event=spec.event,
        role=spec.role,
        position=i,
        unit=unit,
        case_index=case,
        view=view,
        response=spec.field,
        description=spec.description,
        prompt_sha256=files.digest(row["prompt"].encode()),
    )


def recover(split, items):
    """Check the full split, including the field names, before returning any text."""
    spec = definition(split)
    out = []
    for i, row in enumerate(items):
        if (
            type(row) is not dict
            or set(row) != set(COLUMNS)
            or any(type(row[k]) is not int for k in ("position", "unit", "case_index", "view"))
        ):
            raise ValueError("Changed question schema")
        q = {"id": row["id"], "prompt": row["prompt"]}
        if row != fields(split, q, i):
            raise ValueError("Changed prompt or grouping")
        out.append(q)
    raw = transfer.lines(out)
    if len(out) != spec.count or len(raw) != spec.size or files.digest(raw) != spec.sha256:
        raise ValueError("Expected the published question bytes in order")
    return out


def questions(db, split="torque_bid"):
    definition(split)
    return recover(split, records(db, "questions", split))


def packet(db, split="torque_bid"):
    return transfer.lines(questions(db, split))


def replay(db):
    """Rebuild all nine original packets with no access to an experiment checkout."""
    sizes = {}
    for name in EVENTS:
        sizes[name] = len(packet(db, name))
    return dict(prompts=sum(COUNTS["questions"].values()), packets=len(sizes), bytes_by_split=sizes)
