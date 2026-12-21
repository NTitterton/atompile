"""A complete nominal turn as a filter on already recorded lists of five."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from atompile.curriculum import examples
from atompile.fetch import digest
from nanollm.gears import transfer
from nanollm.gears.parts import REFERENCE
from nanollm.gears.tournament import fingerprint

from . import episode
from . import questions as q

CONFIG = Path("configs/cycle-filter.json")
TRANSFER = Path("configs/transfer.json")
PARENT = Path("artifacts/atompile/revisions")
ROOT = Path("runs/cycle-filter")
REPORT = Path("reports/cycle-filter.json")
METHODS = ("ranking", "editor", "revised", "supervised", "self_play", "blind")
VERSION = "nominal-turn-v1"


def settings(parent=PARENT):
    spec = q.read(CONFIG)
    if (
        spec["version"] != VERSION
        or spec["revision_manifest"] != digest(parent / "manifest.json")
        or spec["transfer_sha256"] != digest(TRANSFER)
        or spec["revision_sha256"] != digest(q.CONFIG)
        or spec["policies"] != list(METHODS)
        or spec["screen"] != ["nominal"]
        or spec["challenge"] != ["near", "far", "reverse"]
        or (spec["per_cell"], spec["skip_per_cell"], spec["calls"], spec["refine_per_cell"])
        != (8, 3, 5, 1)
        or spec["draws"] != 4096
    ):
        raise ValueError("Changed filter specification or revision archive")
    receipts = q.read(parent / "manifest.json")["files"]
    for name in ("plan.json", "policies.parquet", "test.parquet", "short.json", "long.json"):
        if digest(parent / name) != receipts[name]:
            raise ValueError(f"Changed source experiment {name}")
    return spec


def selected(rows, previous, skip, count):
    ordered = list(transfer.select(rows, skip + count))
    prior = [(r["slot"], r["id"]) for r in previous["requests"]]
    if [(slot, row.id) for slot, row in ordered if slot < skip] != prior:
        raise ValueError("Original complete-cycle subset changed")
    new = [(slot - skip, row) for slot, row in ordered if slot >= skip]
    if len(new) != 24 * count or {row.id for _, row in new} & {key for _, key in prior}:
        raise ValueError("Incomplete or overlapping cycle panel")
    return new


def menu(row, records):
    """Reconstruct the short scores from the exact measured grids, not just incumbent scores."""
    codes = sorted({code for rec in records.values() for code in rec["actions"]})
    trial = episode.trace(row, codes)
    utility = {a["code"]: a["robust"] for a in trial["attempts"]}
    choices = {}
    for name in METHODS:
        entry = records[name]
        actions = entry["actions"]
        if len(actions) != 5 or len(set(actions)) != 5:
            raise ValueError("Five distinct attempts required")
        first = max(actions, key=utility.__getitem__)
        if entry["move"] != first or entry["short_utility"] != utility[first]:
            raise ValueError("Changed short winner or utility")
        for j, code in enumerate(actions, 1):
            choices[f"{name}-{j}"] = dict(move=code, short=utility[code])
    return choices


def prepare(parent=PARENT):
    spec = settings(parent)
    previous = q.read(parent / "plan.json")
    split = selected(
        list(examples([parent / "test.parquet"])), previous, spec["skip_per_cell"], spec["per_cell"]
    )
    groups = {ex.id: {} for _, ex in split}
    for r in pq.ParquetFile(parent / "policies.parquet").read().to_pylist():
        if r["id"] in groups and r["policy"] in METHODS:
            group = groups[r["id"]]
            if r["policy"] in group:
                raise ValueError("Repeated policy")
            group[r["policy"]] = r
    rows = []
    for slot, ex in split:
        records = groups[ex.id]
        if set(records) != set(METHODS):
            raise ValueError("Missing policy")
        rows.append(
            dict(id=ex.id, brief=json.loads(ex.details), slot=slot, selected=menu(ex, records))
        )
    return dict(
        study=spec,
        requests=rows,
        selection=previous["selection"],
        cad=digest(REFERENCE),
        code={
            **transfer.source_hashes(),
            "nominal.py": digest(Path(__file__)),
            "episode.py": digest(Path(episode.__file__)),
        },
    )


def phase(plan, lock=None):
    spec = plan["study"]
    base = q.read(TRANSFER)
    names = spec["screen" if lock is None else "challenge"]
    if lock is not None and lock["plan"] != fingerprint(plan):
        raise ValueError("Different proposals under the filter lock")
    cfg = dict(
        version=base["version"],
        dt_ps=base["dt_ps"],
        cases={k: base["cases"][k] for k in names},
        refine_per_cell=spec["refine_per_cell"] if lock is None else 0,
    )
    return {**plan, "config": cfg, "lock": fingerprint(lock) if lock is not None else None}


def choose(candidates, accepted):
    """First maximum. Keep the original winner when all five nominal turns fail."""
    order = sorted(candidates, key=lambda item: -item["short"])
    if len(order) != 5 or len({x["move"] for x in order}) != 5:
        raise ValueError("Expected five distinct mounts")
    passes = [p["move"] for p in order if accepted[p["move"]]]
    return dict(
        original=order[0]["move"],
        filtered=passes[0] if passes else order[0]["move"],
        nominal_passes=len(passes),
    )


def lock_choices(plan, attested, results):
    decisions = []
    for i, request in enumerate(plan["requests"]):
        proposals = request["selected"]
        passes = {
            a["move"]: results[i, a["move"]]["nominal"]["admissible"] for a in proposals.values()
        }
        decisions.append(
            {
                name: choose([proposals[f"{name}-{n}"] for n in range(1, 6)], passes)
                for name in METHODS
            }
        )
    return dict(plan=fingerprint(plan), screen=attested, decisions=decisions)


def attest(folder, data, builds):
    files = [folder / "runs" / f"{i:03d}-{code}.json" for i, code in sorted(data)]
    if set(files) != set((folder / "runs").glob("*.json")):
        raise ValueError("Unplanned motion records")
    if len(set(fingerprint(x) for x in builds.values())) != 1:
        raise ValueError("Mixed native builds")
    return dict(
        recipe=digest(folder / "recipe.json"),
        motions=hashlib.sha256("".join(digest(f) for f in files).encode("ascii")).hexdigest(),
        build=next(iter(builds.values())),
        distinct=len(files),
        trials=sum(len(rows) for rows in data.values()),
        steps=sum(row["steps"] for rows in data.values() for row in rows.values()),
    )


def evaluate(plan, root, mode, workers):
    first, second, file = root / "screen", root / "challenge", root / "locked.json"
    if mode != "screen" and not file.is_file():
        raise FileNotFoundError("Seal nominal choices before any challenge")
    if not file.is_file() and second.exists():
        raise ValueError("Found challenges without an earlier selection lock")
    warm, builds = transfer.run(phase(plan), first, workers if mode == "screen" else 0)
    proof = attest(first, warm, builds)
    chosen = lock_choices(plan, proof, warm)
    if mode == "screen":
        q.store_json(file, chosen)
    if chosen != q.read(file):
        raise ValueError("Nominal results or selected actions changed")
    print(
        "Nominal lock", digest(file), proof["distinct"], proof["trials"], proof["steps"], flush=True
    )
    if mode == "screen":
        return
    if mode == "challenge" and proof["build"] != transfer.compiled():
        raise ValueError("Challenge needs the original simulator build")
    stress, engines = transfer.run(
        phase(plan, chosen), second, workers if mode == "challenge" else 0
    )
    if builds != engines or warm.keys() != stress.keys():
        raise ValueError("Unequal comparison")
    return chosen, warm, stress, attest(second, stress, engines)
