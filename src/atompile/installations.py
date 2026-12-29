"""Merge dual-drive training games by installation, machine and integration settings.

No player outputs or deployment results belong in this table. The optional
exposure check projects only site identity fields from public evaluation games.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import drive_choices, guide, mounting_labels, rebuild_game, shim_game, shim_results, tables
from .snapshot import Snapshot

FORMAT = "atompile-installations-v1"
SHIMS = "shims"
REPEATS = "mounting-repeats"
REBUILD = "rebuild"
MODES = {
    "train": (20.0, 16),
    "resolution": (5.0, 16),
    "half": (2.5, 16),
    "quarter": (1.25, 16),
    "long": (5.0, 48),
    "deep": (1.25, 48),
}
FOLDS = 5
CASES = tuple(f"{d}.{c}" for d in shim_game.STARTS for c in shim_game.CASES)
SITE = pa.struct([(k, pa.int8() if k == "start" else pa.float64()) for k in shim_game.AXES])
BUILD = pa.struct(
    [(k, pa.float64() if k in ("span", "axial") else pa.int16()) for k in drive_choices.FIELDS]
)
ADDRESS = pa.struct(
    dict(
        edition=pa.string(),
        split=pa.string(),
        id=pa.string(),
        move=pa.string(),
        candidate=pa.int8(),
    )
)
SCHEMA = pa.schema(
    dict(
        site_key=pa.string(),
        shims_id=pa.string(),
        fold=pa.int8(),
        installation=SITE,
        machine=BUILD,
        maximum_step_fs=pa.float64(),
        pitches=pa.int8(),
        passed=pa.list_(pa.int8(), 8),
        score=pa.float64(),
        work_credit=pa.float64(),
        weight=pa.float64(),
        origins=pa.list_(ADDRESS),
    )
)


def site_key(site):
    """Exact input coordinates. Normalize negative zero and use a fixed byte order."""
    rebuild_game.conditions(site)
    start, *values = (site[k] for k in shim_game.AXES)
    raw = struct.pack("<B5d", start, *(x or 0.0 for x in values))
    return hashlib.sha256(b"S8-H16/rivals-v1\0" + raw).hexdigest()


def fold(key):
    return int(key[:8], 16) % FOLDS


def holdouts(db, name):
    """Only compare the identifiers and normalized inputs. Each repeat uses its main site."""
    sizes = (
        shim_results.SIZES
        if name == SHIMS
        else {k: n for k, n in rebuild_game.STAGES.items() if k != "train"}
    )
    ids = {s: {} for s in sizes}
    for batch in db.batches("games", "test", columns=["id", "stage", "installation"]):
        for r in batch.to_pylist():
            stage = r["stage"]
            if stage not in ids:
                raise ValueError("Unexpected deployment stage")
            items = ids[stage]
            i = len(items)
            if i >= sizes[stage] or r["id"] != f"{stage}.{i:04d}":
                raise ValueError("Unexpected evaluation order")
            items[i] = site_key(r["installation"])
    if {k: len(v) for k, v in ids.items()} != sizes or len(set(ids["test"].values())) != sizes[
        "test"
    ]:
        raise ValueError("Missing or duplicated test sites")
    if any(ids["test"][i] != x for panel in ids.values() for i, x in panel.items()):
        raise ValueError("Repeat with a different installation")
    return set(ids["test"].values())


def sources(db):
    """Yield the original training site ID even for renumbered and repeated games."""
    original = {}
    for i, row in enumerate(shim_results.rows(db[SHIMS], "games", "train")):
        shim_game.validate(row)
        if row["id"] != f"train.{i:04d}":
            raise ValueError("Shims training order changed")
        original[i] = row
        yield SHIMS, "train", row["id"], row
    if len(original) != 1536:
        raise ValueError("Missing Shims installations")
    fine = {}
    for i, row in enumerate(shim_results.rows(db[SHIMS], "games", "resolution"), 4):
        shim_results.check_game(row)
        if (
            i > 131
            or row["stage"] != "resolution"
            or row["id"] != f"resolution.{i:04d}"
            or shim_results.association(row) != shim_results.association(original[i])
        ):
            raise ValueError("Wrong site in the Shims resolution panel")
        fine[i] = row
        yield SHIMS, "resolution", original[i]["id"], row
    if len(fine) != 128:
        raise ValueError("Incomplete resolution panel")
    if REPEATS in db:
        panels = mounting_labels.organize(shim_results.rows(db[REPEATS], "games", "train"))
        for stage, items in panels.items():
            for i, row in items.items():
                if (
                    stage == "train"
                    and original[i] != row
                    or stage == "resolution"
                    and fine[i] != row
                ):
                    raise ValueError("A copied Shims game differs from its source")
                yield REPEATS, "train", original[i]["id"], row
    if REBUILD in db:
        count = 0
        for i, row in enumerate(shim_results.rows(db[REBUILD], "games", "train")):
            rebuild_game.validate(row, "train", i)
            prior = original[rebuild_game.SOURCES[i]]
            if prior["installation"] != row["installation"] or any(
                [prior[field][j] for j in (4, 0, 3)] != row[field][:3]
                for field in ("machines", "passed", "score", "work")
            ):
                raise ValueError("Different installation or reused Rebuild outcome")
            yield REBUILD, "train", prior["id"], row
            count += 1
        if count != len(rebuild_game.SOURCES):
            raise ValueError("Incomplete Rebuild training panel")


def merge(games):
    """Keep every origin, including aliases, while counting each set of eight starts once."""
    merged = {}
    by_id = {}
    names = {}
    by_source = {}
    for name, split, uid, row in games:
        site = row["installation"]
        group = site_key(site)
        if by_id.setdefault(uid, group) != group or names.setdefault(group, uid) != uid:
            raise ValueError("Training ID and normalized site do not agree")
        step, pitches = MODES[row["stage"]]
        moves = rebuild_game.MOVES if name == REBUILD else tuple(shim_game.CODES)
        stats = by_source.setdefault(name, dict(games=0, actions=0, aliases=0, reused=0, added=0))
        stats["games"] += 1
        seen = set()
        if not all(
            len(row[k]) == len(moves) for k in ("machines", "candidate", "passed", "score", "work")
        ):
            raise ValueError("Missing training action")
        for j, move in enumerate(moves):
            machine = row["machines"][j]
            design = tuple(machine[k] for k in drive_choices.FIELDS)
            key = group, design, step, pitches
            address = dict(
                edition=name, split=split, id=row["id"], move=move, candidate=row["candidate"][j]
            )
            bits = row["passed"][j]
            score = row["score"][j]
            credit = row["work"][j]
            if (
                len(bits) != 8
                or any(type(v) is not int or v not in (0, 1) for v in bits)
                or score != (sum(bits) + 8 * all(bits)) / 16
                or not math.isfinite(credit)
                or credit < 0
            ):
                raise ValueError("Invalid training outcomes")
            stats["actions"] += 1
            if key in merged:
                r = merged[key]
                if bits != r["passed"] or score != r["score"] or credit != r["work_credit"]:
                    raise ValueError("Different outcomes for a shared simulation")
                if key in seen:
                    if (
                        r["origins"][-1]["candidate"] != address["candidate"]
                        or r["origins"][-1]["edition"] != name
                    ):
                        raise ValueError("Incorrect candidate for a repeated letter")
                    stats["aliases"] += 1
                else:
                    if any(z["edition"] == name for z in r["origins"]):
                        raise ValueError("Duplicated game")
                    stats["reused"] += 1
            else:
                r = merged[key] = dict(
                    site_key=group,
                    shims_id=uid,
                    fold=fold(group),
                    installation=site,
                    machine=machine,
                    maximum_step_fs=step,
                    pitches=pitches,
                    passed=bits,
                    score=score,
                    work_credit=credit,
                    origins=[],
                )
                stats["added"] += 1
            r["origins"].append(address)
            seen.add(key)
    if not merged:
        raise ValueError("Missing training measurements")
    panels = Counter((g, m) for g, m, _, _ in merged)
    machines = Counter(g for g, _ in panels)
    for (g, m, _, _), r in merged.items():
        r["weight"] = 1.0 / (machines[g] * panels[g, m])
    if not math.isclose(math.fsum(r["weight"] for r in merged.values()), len(names)):
        raise ValueError("Unexpected weight sum")
    freq = Counter(fold(k) for k in names)
    return list(merged.values()), dict(
        sources=by_source,
        sites=len(names),
        sites_by_fold=[freq[i] for i in range(FOLDS)],
        actions=sum(k["actions"] for k in by_source.values()),
        aliases=sum(k["aliases"] for k in by_source.values()),
        reused=sum(k["reused"] for k in by_source.values()),
        site_machine_pairs=len(panels),
        settings=len(merged),
        starts=8 * len(merged),
        modes=[
            dict(maximum_step_fs=h, pitches=n, settings=total)
            for (h, n), total in sorted(Counter((h, n) for _, _, h, n in merged).items())
        ],
    )


def collect(db, *, check_tests=False):
    """Return an Arrow table and a count of independent inputs versus repeated settings."""
    if SHIMS not in db or set(db) - {SHIMS, REBUILD, REPEATS}:
        raise ValueError("Use Shims with optional Mounting Repeats and Rebuild")
    values, stats = merge(sources(db))
    report = dict(
        format=FORMAT,
        manifests={k: v.sha256 for k, v in sorted(db.items())},
        start_order=list(CASES),
        **stats,
    )
    if check_tests:
        known = {r["site_key"] for r in values}
        counts = report["test_sites"] = {}
        for name in (SHIMS, REBUILD):
            if name in db:
                held = holdouts(db[name], name)
                if known.intersection(held):
                    raise ValueError(
                        "Test installation occurs in training or an earlier test panel"
                    )
                known.update(held)
                counts[name] = len(held)
    header = json.dumps(report, sort_keys=True, separators=(",", ":"))
    data = pa.Table.from_pylist(values, schema=SCHEMA.with_metadata({"atompile": header}))
    return data, report


def export(table, path):
    """Validate the written file before installing it. Never overwrite an earlier result."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError("Use a new path for this table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        saved = Path(tmp) / "installations.parquet"
        pq.write_table(table, saved, compression="zstd", row_group_size=512)
        actual = pq.ParquetFile(saved).read(use_threads=False)
        if not table.equals(actual) or table.schema.metadata != actual.schema.metadata:
            raise ValueError("Different rows or metadata after writing")
        os.link(saved, path)


def selection(*, repeats=False, rebuild=False, check_tests=False):
    needed = {SHIMS: [("games", "train"), ("games", "resolution")]}
    if repeats:
        needed[REPEATS] = [("games", "train")]
    if rebuild:
        needed[REBUILD] = [("games", "train")]
    if check_tests:
        for name in (SHIMS, REBUILD):
            if name in needed:
                needed[name].append(("games", "test"))
    return needed


def read(
    root=tables.DEFAULT,
    *,
    repeats=False,
    rebuild=False,
    check_tests=False,
    download=False,
    limit_mb=12,
):
    editions = guide.read()["editions"]
    needed = selection(repeats=repeats, rebuild=rebuild, check_tests=check_tests)
    if set(needed) - set(editions):
        raise ValueError("Select only editions in the installed table guide")
    if download:
        total = 0
        for name, keys in needed.items():
            info = editions[name]
            shards = {(t["config"], t["split"]): t["parts"] for t in info["tables"]}
            total += info["manifest_bytes"] + info["other_bytes"]
            total += sum(guide.sizes(shards[k], 0, None)["parquet_bytes"] for k in keys)
        if type(limit_mb) is not int or limit_mb < 1 or total > limit_mb * 1_000_000:
            raise ValueError(f"Selected files may need {total} bytes. Increase --limit-mb")
        for name, keys in needed.items():
            tables.obtain(name, tables=keys, out=root, limit_mb=limit_mb)
    db = {name: Snapshot(Path(root) / name, sha256=editions[name]["manifest"]) for name in needed}
    return collect(db, check_tests=check_tests)


def configure(sub):
    p = sub.add_parser(
        "installations", help="Merge dual-drive training games without duplicating starts"
    )
    p.add_argument(
        "--root",
        type=Path,
        default=tables.DEFAULT,
        help="Directory containing the downloaded editions",
    )
    p.add_argument("--download", action="store_true", help="Download just the selected game tables")
    p.add_argument(
        "--limit-mb",
        type=int,
        default=12,
        help="Maximum total bytes in selected files, in decimal MB",
    )
    p.add_argument(
        "--repeats", action="store_true", help="Include the finer and longer Mounting Repeats"
    )
    p.add_argument("--rebuild", action="store_true", help="Include Rebuild training games")
    p.add_argument(
        "--check-tests",
        action="store_true",
        help="Also check test identities for overlap. Requires games/test",
    )
    p.add_argument("--parquet", type=Path, help="New file for the grouped training rows")
    p.add_argument(
        "--json", action="store_true", help="Print the counts and source digests as JSON"
    )


def run(a):
    if a.parquet and (a.parquet.exists() or a.parquet.is_symlink()):
        raise FileExistsError("Use a new path for this table")
    data, info = read(
        a.root,
        repeats=a.repeats,
        rebuild=a.rebuild,
        check_tests=a.check_tests,
        download=a.download,
        limit_mb=a.limit_mb,
    )
    if a.parquet:
        export(data, a.parquet)
    if a.json:
        print(json.dumps(info, indent=2))
        return
    print(
        info["sites"],
        "training installations,",
        info["site_machine_pairs"],
        "distinct site and machine pairs",
    )
    print("Installations per fold", *info["sites_by_fold"])
    print(
        info["actions"],
        "menu entries,",
        info["aliases"],
        "alias entries,",
        info["reused"],
        "copied across editions",
    )
    print(info["settings"], "settings,", info["starts"], "simulated starts")
    if a.check_tests:
        print("Disjoint test installations", info["test_sites"])
    if a.parquet:
        print("Training data", a.parquet)
