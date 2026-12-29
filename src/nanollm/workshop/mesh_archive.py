"""Publish complete signed-load measurements with the terminal atom positions and forces."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from atompile import integrity
from atompile import loaded_gears as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import body_archive as base
from . import mesh_trials as lab
from . import rim_archive
from .body_archive import BOOL, FLOAT, INT, TEXT, VECTOR, encoded

p = lab.pair
NAME = "loaded-mesh"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/loaded-mesh.md")
RECEIPT = Path("reports/loaded-mesh-dataset.json")
PROOF = Path("reports/loaded-mesh-audit.json")
CHUNK = 16
PARTS = pa.schema(
    dict(
        id=TEXT,
        geometry_sha256=TEXT,
        teeth=INT,
        atomic_numbers=pa.list_(INT),
        positions_angstrom=VECTOR,
        bond_index=pa.list_(pa.list_(INT, 2)),
        anchors=pa.list_(INT),
    )
)
REQUESTS = pa.schema(
    dict(
        key=TEXT,
        drawing=TEXT,
        index=INT,
        turn=FLOAT,
        load_pN_nm=INT,
        initial_lag=FLOAT,
        final_lag=FLOAT,
        initial_input_pN_nm=FLOAT,
        final_input_pN_nm=FLOAT,
        ideal_pN_nm=FLOAT,
        holder_pN_nm=FLOAT,
        support_nN=FLOAT,
        gap=FLOAT,
        energy_eV=FLOAT,
        status=TEXT,
        flags=pa.list_(TEXT),
        extra_cc=BOOL,
        state_sha256=TEXT,
        offset=INT,
        measurement_json=TEXT,
        audit_json=TEXT,
    )
)
STATES = pa.schema(
    dict(key=TEXT, panel=TEXT, state_sha256=TEXT, positions_angstrom=VECTOR, forces_eV_A=VECTOR)
)
TASK = pa.schema(
    dict(rules_json=TEXT, results_json=TEXT, plan_sha256=TEXT, verification_sha256=TEXT)
)


def sources():
    controls = (lab.SPEC, p.scan.t.SPEC)
    reports = (
        p.PILOT,
        lab.PLAN,
        lab.REPORT,
        lab.PROOF,
        lab.RESULTS,
        p.scan.p.PICKS,
        p.scan.REPORT,
        Path("sources/catalog.json"),
        Path("sources/objects.csv"),
        Path("third_party/Diamond_Machine_Parts.LICENSE"),
    )
    return {**{"rules-" + k.name: k for k in controls}, **{k.name: k for k in reports}}


def details():
    modules = (
        api,
        api.gear_states,
        api.mesh_results,
        api.mesh_state,
        base,
        rim_archive,
        lab,
        p,
        p.solve,
        p.solve.sector_metric,
        p.stationary,
        lab.scan,
        lab.scan.t,
        lab.scan.p,
        lab.scan.m,
        lab.d,
        lab.d.f,
        turn_live,
        package,
    )
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(q) for k, q in sources().items()},
        raw={path.name: digest(path) for path in (lab.RAW, p.scan.RAW)},
        scripts={m.__name__: digest(Path(m.__file__)) for m in modules},
    )


def rotors():
    control = p.gears(api.CONTROL)
    parts = {"S8": control.driver, api.CONTROL: control.follower}
    for k in api.SUBMISSIONS:
        mesh = p.gears(k)
        if lab.d.f.signature(mesh.driver) != lab.d.f.signature(control.driver):
            raise ValueError("Different input gear")
        parts[k] = mesh.follower
    records = []
    for key, item in parts.items():
        z, x = item.atoms.numbers, item.atoms.xyz
        row = dict(
            id=key,
            geometry_sha256=lab.d.f.signature(item),
            teeth=item.teeth,
            atomic_numbers=z.tolist(),
            positions_angstrom=x.tolist(),
            bond_index=item.bonds.tolist(),
            anchors=np.flatnonzero((z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)).tolist(),
        )
        api.Body.from_row(row)
        records.append(row)
    return pa.Table.from_pylist(records, schema=PARTS)


def task():
    result = lab.d.read(lab.RESULTS)
    if (
        result["plan"] != digest(lab.PLAN)
        or result["measurements"] != digest(lab.REPORT)
        or result["audit"] != digest(lab.PROOF)
    ):
        raise ValueError("Different comparison")
    row = dict(
        rules_json=encoded(lab.settings()),
        results_json=encoded(result),
        plan_sha256=digest(lab.PLAN),
        verification_sha256=digest(lab.PROOF),
    )
    return pa.Table.from_pylist([row], schema=TASK)


def original(split):
    if split == "calibration":
        control = lab.d.read(p.PILOT)
        return [dict(key="reference", record=control["row"], check=control["audit"])]
    if split != "practice":
        raise ValueError("Invalid split")
    args = SimpleNamespace(plan=digest(lab.PLAN), stage="check", records=lab.RAW, out=lab.REPORT)
    return lab.archive(args)[1]


def measurements(split):
    output = []
    config = lab.settings()
    offset = 0
    for entry in original(split):
        row = api.describe(entry["key"], entry, config, offset)
        if api.identify(row) != split:
            raise ValueError("Wrong panel")
        output.append(
            dict(
                **row, measurement_json=encoded(entry["record"]), audit_json=encoded(entry["check"])
            )
        )
        offset += int(row["state_sha256"] is not None)
    if not offset:
        raise ValueError("Cannot package a panel without a measured endpoint")
    return pa.Table.from_pylist(output, schema=REQUESTS)


def states(root, split, requests):
    """Do not allocate Python objects for more than one shard of states."""
    root = root.resolve(strict=True)
    buffer = []
    total = 0
    for item in requests.to_pylist():
        if api.identify(item) != split:
            raise ValueError("Wrong panel")
        if item["offset"] is None:
            continue
        key = item["key"]
        file = root / (
            "mesh-pilot/reference.bin" if split == "calibration" else f"loaded-mesh/{key}/state.bin"
        )
        if file.resolve(strict=True) != file or item["offset"] != total:
            raise ValueError("Unexpected atom file or offset")
        n = api.TARGETS["S8"] + api.TARGETS[item["drawing"]]
        raw = lab.read_checked(file, n * 48)
        a = api.gear_states.array(n, raw, item["state_sha256"])
        buffer.append(
            dict(
                key=key,
                panel=split,
                state_sha256=item["state_sha256"],
                positions_angstrom=a[:, :3].tolist(),
                forces_eV_A=a[:, 3:].tolist(),
            )
        )
        total += 1
        if len(buffer) == CHUNK:
            yield pa.Table.from_pylist(buffer, schema=STATES)
            buffer.clear()
    if buffer:
        yield pa.Table.from_pylist(buffer, schema=STATES)


def prepare(dest, root):
    pkg = Package(dest, link_large=True)
    for filename, source in sources().items():
        pkg.add(source, "provenance/" + filename)
    package.store(pkg, "rotors", "geometry", "geometry", rotors())
    package.store(pkg, "task", "practice", "practice", task())
    for split in api.SPLITS:
        data = measurements(split)
        package.store(pkg, "measurements", split, split, data)
        for i, table in enumerate(states(root, split, data)):
            package.store(pkg, "states", split, f"{split}-{i:03d}", table)
        print(split, len(data), pkg.totals["states"][split], flush=True)
    pkg.finish(
        CARD, "AtomPile Loaded Mesh", "measurements", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals:
        raise ValueError("Incomplete manifest")
    return dict(
        **integrity.verify(dest, sha256=sha), **details(), counts=db.counts, card=digest(CARD)
    )


def recover(db, shapes, split):
    states_iter = iter(api.rows(db, "states", split, batch_size=1))
    count = sites = usable = 0
    for item, entry in api.sequence(db, split):
        if item["offset"] is None:
            continue
        data = next(states_iter, None)
        if data is None:
            raise ValueError("Missing endpoint")
        restored = api.restore(shapes, item, entry, data)
        count += 1
        usable += int(item["status"] == "usable")
        sites += len(restored.values)
        if count % 128 == 0:
            print(split, count, "states", flush=True)
    if next(states_iter, None) is not None or count != db.counts["states"][split]:
        raise ValueError("Extra or missing atomic records")
    return dict(checked=count, atom_records=sites, usable=usable)


def check(folder, sha, public=False):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(v) for k, v in sources().items()):
            raise ValueError("Different provenance records")
    db = api.evidence(folder, sha256=sha)
    rim_archive.same(db, "task", "practice", task())
    rim_archive.same(db, "rotors", "geometry", rotors())
    shapes = api.library(db)
    panels = {}
    for split in api.SPLITS:
        rim_archive.same(db, "measurements", split, measurements(split))
        panels[split] = recover(db, shapes, split)
    actual = api.grade(db)
    expected = lab.d.read(lab.RESULTS)
    (exported,) = api.rows(db, "task", "practice")
    if (
        any(expected[k] != v for k, v in actual.items())
        or json.loads(exported["results_json"]) != expected
        or panels["practice"]["usable"] != 1024 - len(actual["unavailable"])
        or panels["practice"]["atom_records"] != lab.d.read(lab.PROOF)["atom_records"]
    ):
        raise ValueError("Changed scientific result")
    return dict(
        dataset=db.sha256,
        counts=db.counts,
        **details(),
        verified=panels,
        states=sum(x["checked"] for x in panels.values()),
        atom_records=sum(x["atom_records"] for x in panels.values()),
    )
