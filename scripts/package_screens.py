"""Distribute two reusable observations for a gear placement without any direct grades."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import fast_tables as fast
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from atompile.atlas import referenced
from atompile.fetch import atomic_json, digest
from atompile.integrity import verify
from atompile.release import Package
from atompile.snapshot import Snapshot

static = fast.source
cf, fe = fast.cf, fast.fe
DEFAULT = Path("artifacts/experiments/screens")
CARD = Path("cards/screens.md")
REPORT = Path("reports/screens.json")
INPUTS = {
    "contacts": (static.DEST, static.REPORT, 9750),
    "estimates": (fast.DEST, fast.RECEIPT, 151800),
}
PARENT = ("Diamond_Machine_Parts.LICENSE", "catalog.json", "objects.csv")
SOURCES = {
    "contacts.json": static.REPORT,
    "estimates.json": fast.RECEIPT,
    "contact-fields.json": static.CONFIG,
    "fast-turns.json": fast.CONFIG,
    "conditions.json": fast.turn_live.RECIPES,
}


def read(path):
    return json.loads(path.read_bytes())


def directory(obs, sim):
    rows = []
    groups = {k: role for role, names in static.bank.GEARS.items() for k in names}
    if (
        len(groups) != sum(map(len, static.bank.GEARS.values()))
        or sorted(groups) != list(cf.PAIRS)
        or sorted(sim["params"]) != list(cf.PAIRS)
        or obs["cad"] != sim["cad"]
        or len(obs["cad"]) != 6
        or len(set(obs["cad"].values())) != 6
    ):
        raise ValueError("Missing mesh, duplicate CAD or overlapping partitions")
    for mesh in cf.PAIRS:
        driver, follower = mesh.split("-")
        p = sim["params"][mesh]
        n, m = int(driver[1:]), int(follower[1:])
        if (
            p["a"] != math.tau / n
            or p["b"] != math.tau / m
            or p["pitches"] != math.lcm(n, m)
            or not 0 < p["inertia"] < 1e9
        ):
            raise ValueError("Unexpected mesh geometry")
        rows.append(
            dict(
                mesh=mesh,
                partition=groups[mesh],
                driver=obs["cad"][driver],
                follower=obs["cad"][follower],
                driver_teeth=n,
                follower_teeth=m,
                repeat_pitches=p["pitches"],
                follower_inertia_ev_ps2=p["inertia"],
            )
        )
    return pa.Table.from_pylist(rows)


def check_scans(data, scans):
    """Check the menu for every mesh and clock, including failures."""
    totals = Counter()
    for i, mesh in enumerate(cf.PAIRS):
        for j, clock in enumerate(cf.CLOCKS):
            name = f"{mesh}-k{clock}"
            z = data[i, :, :, j]
            counts = Counter(
                dict(
                    zip(
                        fast.ft.STATES,
                        np.bincount(z[..., 0].astype(int).ravel(), minlength=4).tolist(),
                        strict=True,
                    )
                )
            )
            row = scans[name]
            if (
                row["hash"] != fe.ta.array_key(z)
                or row["rows"] != sum(counts.values())
                or row["states"] != dict(counts)
            ):
                raise ValueError("Different motion estimates")
            totals.update(counts)
    if len(scans) != 30 or sum(totals.values()) != INPUTS["estimates"][2]:
        raise ValueError("Unexpected estimate count")
    return dict(totals)


def records(snapshot):
    fields, turns = read(static.REPORT), read(fast.RECEIPT)
    shards = {k: v for k, v in sorted(snapshot.files.items()) if v.get("config") == static.TABLE}
    if (
        fields["parent"] != snapshot.sha256
        or turns["source"] != snapshot.sha256
        or fields["inputs"] != snapshot.tables(static.TABLE)
        or len(shards) != 30
        or fields["poses"] != 8307000
        or turns["fields"] != digest(static.REPORT)
    ):
        raise ValueError("Wrong v1 parent or processing lineage")
    return directory(fields, turns), shards


def inspect(root, sha, snapshot):
    result = verify(root, sha256=sha)
    meshes, shards = records(snapshot)
    expected = set()
    for name, path in SOURCES.items():
        expected.add("provenance/" + name)
        if digest(root / "provenance" / name) != digest(path):
            raise ValueError("Changed screen provenance")
    for name in PARENT:
        key = "provenance/" + name
        expected.add(key)
        if digest(root / key) != snapshot.files[key]["sha256"]:
            raise ValueError("Changed source notice")
    expected.add("provenance/fields.json")
    if read(root / "provenance/fields.json") != shards:
        raise ValueError("Changed v1 inputs")
    key = "data/meshes/grid/meshes.parquet"
    expected.add(key)
    if not pq.read_table(root / key, use_threads=False).equals(meshes):
        raise ValueError("Changed mesh assignments")
    contacts, estimates = (root / "data" / k / "grid" / v[0].name for k, v in INPUTS.items())
    grid = static.check(contacts, static.REPORT)
    sim = fast.read(estimates)
    counts = check_scans(sim.data, read(fast.RECEIPT)["scans"])
    wanted = {"meshes": {"grid": len(meshes)}}
    for k, (path, _, n) in INPUTS.items():
        expected.add(f"data/{k}/grid/{path.name}")
        wanted[k] = {"grid": n}
    manifest = read(root / "manifest.json")
    if set(manifest["files"]) != expected or manifest["counts"] != wanted:
        raise ValueError("Unexpected screen contents")
    # A setting belongs to one and only one stationary mounting.
    stationary = list(cf.addresses())
    interior = set()
    if len(set(stationary)) != len(stationary):
        raise ValueError("Duplicated contact grid")
    for i, address in enumerate(fe.addresses()):
        point = address[:4]
        if i % 20 == 0:
            if point in interior:
                raise ValueError("Repeated interior mounting")
            interior.add(point)
            current = point
        if current != point:
            raise ValueError("Misaligned stress menu")
    if len(interior) != 7590 or not interior < set(stationary):
        raise ValueError("Motion grid outside stationary measurements")
    return dict(
        **result,
        parent=snapshot.sha256,
        poses=read(static.REPORT)["poses"],
        measurements=int(grid.data.size),
        positions=len(interior),
        states=counts,
        tables={k: read(p)["sha256"] for k, (_, p, _) in INPUTS.items()},
        builder=digest(Path(__file__)),
    )


def publish(root, snapshot):
    if root.exists() or root.is_symlink():
        raise FileExistsError("Use a fresh directory or verify the existing one")
    meshes, shards = records(snapshot)
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        path = Path(tmp)
        pkg = Package(path / "screens", link_large=False)
        for k, (table, receipt, n) in INPUTS.items():
            pkg.table(k, "grid", table, rows=n, sha256=read(receipt)["sha256"])
        pq.write_table(meshes, path / "meshes.parquet", compression="zstd")
        pkg.table("meshes", "grid", path / "meshes.parquet", rows=10)
        for name in PARENT:
            key = "provenance/" + name
            pkg.add(
                referenced(snapshot.root, snapshot.files, key),
                key,
                sha256=snapshot.files[key]["sha256"],
            )
        atomic_json(path / "fields.json", shards)
        for name, f in {**SOURCES, "fields.json": path / "fields.json"}.items():
            pkg.add(f, "provenance/" + name)
        pkg.finish(CARD, "AtomPile Gear Screens", "estimates", {"PARENT": snapshot.sha256})
        result = inspect(pkg.path, digest(pkg.path / "manifest.json"), snapshot)
        if root.exists() or root.is_symlink():
            raise FileExistsError("Destination changed")
        pkg.path.rename(root)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, default=Path("artifacts/tables/atompile"))
    p.add_argument("--dest", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=REPORT)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.dest.resolve().is_relative_to(a.snapshot.resolve()) or any(
        a.out.resolve().is_relative_to(x.resolve()) for x in (a.snapshot, a.dest)
    ):
        p.error("Keep outputs separate from input snapshots")
    snapshot = Snapshot(a.snapshot, sha256=fast.settings()["parent"])
    if a.verify:
        result = inspect(a.dest, read(a.out)["sha256"], snapshot)
    else:
        result = publish(a.dest, snapshot)
        if not a.out.exists():
            atomic_json(a.out, result)
    if read(a.out) != result:
        raise ValueError("Different screen receipt")
    print(json.dumps(result))
