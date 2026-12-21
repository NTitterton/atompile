"""Storage and integrity checks shared by Full Turns inputs, labels and training."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import full_menu as menu
import full_motions as sim
import pyarrow.parquet as pq

from atompile.fetch import digest
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

POLICY = menu.panel.BASE / "configs/full-policy.json"
CACHE = Path("runs/full-inputs")


def settings():
    spec = menu.panel.read(POLICY)
    sched = menu.panel.read(sim.RECEIPT)
    if (
        digest(sim.RECEIPT) != spec["schedule"]
        or spec["schedule"] != sim.PIN
        or spec["physics"] != digest(menu.CONFIG)
        or spec["physics"] != sched["protocol"]
        or tuple(sched["action_order"]) != ta.CODES
        or ta.CODES != menu.MENU
        or spec["logits"] != ta.N
        or spec["width"] != ta.WIDTH
        or spec["reward"] != ta.RULE
        or set(spec["inputs"]) != set(ta.ROLES)
        or list(ta.CASES) != menu.settings()[0]["cases"]
    ):
        raise ValueError("Changed training schedule or action layout")
    return spec


def path(root, role, name):
    if role not in ta.ROLES or name not in ["prompts", "motions", *ta.COLUMNS]:
        raise ValueError("Unknown game dimension")
    return root / name / (role + ".parquet")


def key(t):
    return fingerprint(t["id"].to_pylist())


def info(table, name):
    ids = table["id"].to_pylist()
    if name == "prompts":
        if table.schema != ta.PROMPT or len(set(ids)) != len(table):
            raise ValueError("Different prompt schema or repeated questions")
        return dict(order=key(table), digest=fingerprint(table.to_pylist()))
    data = ta.unpack(name, table, ids)
    return dict(order=key(table), columns={k: ta.array_key(v) for k, v in data.items()})


def save(root, role, name, table):
    dest = path(root, role, name)
    if len(table) != ta.SIZES[role]:
        raise ValueError("Wrong counts")
    check = info(table, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with TemporaryDirectory(dir=dest.parent) as folder:
            p = Path(folder) / "data.parquet"
            pq.write_table(
                table,
                p,
                compression="zstd",
                compression_level=6,
                use_dictionary=False,
                write_statistics=False,
                row_group_size=256,
            )
            if info(pq.read_table(p), name) != check:
                raise ValueError("Changed values during compression")
            p.rename(dest)
    if info(pq.read_table(dest), name) != check:
        raise ValueError("Different earlier data")
    return dict(rows=len(table), sha256=digest(dest), bytes=dest.stat().st_size, **check)


def load(root, role, name, entry):
    dest = path(root, role, name)
    if digest(dest) != entry["sha256"]:
        raise ValueError(f"Changed {name} {role} data")
    t = pq.read_table(dest)
    if (
        len(t) != entry["rows"]
        or len(t) != ta.SIZES[role]
        or any(v != entry[k] for k, v in info(t, name).items())
    ):
        raise ValueError("Changed values or request order")
    return t


def report(root, name):
    doc = json.loads((root / (name + ".json")).read_bytes())
    if doc["protocol"] != digest(POLICY):
        raise ValueError("Different model comparison")
    return doc
