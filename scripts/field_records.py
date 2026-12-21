"""Read sealed policy decisions and verify the menus, controls and observation order."""

from __future__ import annotations

from pathlib import Path

import cycle_trials as tables
import field_summary as source
import turn_store as store

from atompile.fetch import digest
from nanollm.gears import disjoint as dj
from nanollm.gears import turn_arrays as ta
from nanollm.gears.tournament import fingerprint

panel = store.menu.panel
ROLES = ("validation", "test", "disjoint")


def names():
    spec = source.recipe()
    cfg = source.CONFIG.with_name("placement-coordinates.json")
    if digest(cfg) != spec["coordinates"]:
        raise ValueError("Different policy controls")
    settings = panel.read(cfg)
    out = []
    for arm in (*spec["variants"], "spatial", "geometry"):
        for step in settings["steps"]:
            name = f"{arm}.{step}"
            out.extend(f"{name}.{seed}" for seed in settings["seeds"])
            out.append(name)
    return out


def read(root, stage):
    doc = panel.read(root / f"field-{stage}.json")
    cfg = source.recipe()
    keys = names()
    if (
        stage not in cfg["stages"]
        or doc["stage"] != stage
        or doc["contact"] != source.PIN
        or doc["script"] != digest(Path(__file__).with_name("field_choices.py"))
        or doc["training"] != digest(root / f"field-{stage}-fits.json")
        or doc["comparator"] != digest(root / f"coordinates-{stage}.json")
        or doc["menu"] != dj.PIN
        or doc["policies"] != keys
        or set(doc["roles"]) != set(ROLES)
    ):
        raise ValueError("Different contact experiment or choice record")
    path = root / f"field-{stage}-choices.csv.gz"
    items = list(tables.rows(tables.read(path, doc["choices"])))
    groups = {role: [r for r in items if r["role"] == role] for role in ROLES}
    if [r for block in groups.values() for r in block] != items:
        raise ValueError("Unexpected decision order or role")
    states = panel.read(root / "full-states.json")["roles"]
    limited = dj.questions()
    for role, rows in groups.items():
        if role == "disjoint":
            order = fingerprint([r["id"] for r in limited])
            count = len(limited)
        else:
            order = states[role]["prompts"]["order"]
            count = ta.SIZES[role]
        ids = [r["id"] for r in rows]
        if (
            len(set(ids)) != len(rows)
            or len(ids) != count
            or fingerprint(ids) != order
            or doc["roles"][role] != dict(requests=count, order=order)
            or any(r.keys() != {"id", "role", *keys} for r in rows)
        ):
            raise ValueError("Different request set or missing predictions")
        for i, row in enumerate(rows):
            allowed = limited[i]["codes"] if role == "disjoint" else ta.CODES
            if any(row[k] not in allowed for k in keys):
                raise ValueError("Unregistered placement")
    baseline = panel.read(root / f"coordinates-{stage}.json")
    path = root / f"coordinates-{stage}-choices.csv.gz"
    original = tables.rows(tables.read(path, baseline["choices"]))
    columns = ["id", "role", *(k for k in keys if k.startswith(("geometry.", "spatial.")))]
    for r, q in zip(original, groups["validation"] + groups["test"], strict=True):
        if any(r[k] != q[k] for k in columns):
            raise ValueError("Different control decisions")
    return groups
