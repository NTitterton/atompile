"""Initial AIREBO measurements and repeated outcomes of static holds at launch peaks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa

from atompile import held_peaks as api
from atompile import integrity
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import mesh_archive as mesh
from . import peak_contacts as sim
from .body_archive import BOOL, FLOAT, INT, TEXT, VECTOR, encoded

NAME = "peak-contacts"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/peak-contacts.md")
RECEIPT = Path("reports/peak-contacts-dataset.json")
PROOF = Path("reports/peak-contacts-audit.json")
RULES = ("angle-tolerance", "peak-contacts")
REPORTS = ("angle-tolerance", "peak-control", "peak-contact-plan", "peak-contacts")
RAW = ("angle-tolerance", "peak-contacts")
MODULES = (
    api,
    api.score,
    api.loaded_gears,
    api.mesh_state,
    api.gear_states,
    sim,
    sim.pair,
    sim.solver,
    sim.engine,
    mesh,
    mesh.base,
    mesh.rim_archive,
    package,
    turn_live,
)
CHUNK = 8
STUDY = pa.schema(dict(rules_json=TEXT, plan_json=TEXT, results_json=TEXT, plan_sha256=TEXT))
CONTACTS = pa.schema(
    dict(
        id=INT,
        peak_id=INT,
        source=TEXT,
        position=INT,
        direction=TEXT,
        alignment=TEXT,
        drawing=TEXT,
        time_ps=FLOAT,
        driver_rad=FLOAT,
        follower_rad=FLOAT,
        trace_sha256=TEXT,
        rigid_nN=FLOAT,
        held_nN=FLOAT,
        valid=BOOL,
        stop=TEXT,
        flags=pa.list_(TEXT),
        relaxed_row=INT,
        relaxed_sha256=TEXT,
        drop_eV=FLOAT,
        residual_eV_A=FLOAT,
        initial_sha256=TEXT,
        initial_energy_eV=FLOAT,
        peak_json=TEXT,
        measurement_json=TEXT,
    )
)
STATES = pa.schema(
    dict(
        id=INT,
        stage=TEXT,
        drawing=TEXT,
        state_sha256=TEXT,
        energy_eV=FLOAT,
        positions_angstrom=VECTOR,
        forces_eV_A=VECTOR,
    )
)


def sources():
    return {
        **{"rules-" + k + ".json": Path("configs") / (k + ".json") for k in RULES},
        **{k + ".json": Path("reports") / (k + ".json") for k in REPORTS},
        "catalog.json": Path("sources/catalog.json"),
        "objects.csv": Path("sources/objects.csv"),
        "Diamond_Machine_Parts.LICENSE": Path("third_party/Diamond_Machine_Parts.LICENSE"),
    }


def details():
    return dict(
        package=digest(Path(__file__)),
        sources={k: digest(v) for k, v in sources().items()},
        raw={k + ".json.gz": digest(Path("reports") / (k + ".json.gz")) for k in RAW},
        scripts={m.__name__: digest(Path(m.__file__)) for m in MODULES},
    )


def rotors(meshes):
    def item(key, part):
        z, x = part.atoms.numbers, part.atoms.xyz
        row = dict(
            id=key,
            geometry_sha256=api.SHAPES[key][1],
            teeth=part.teeth,
            atomic_numbers=z.tolist(),
            positions_angstrom=x.tolist(),
            bond_index=part.bonds.tolist(),
            anchors=np.flatnonzero((z == 6) & (np.hypot(x[:, 0], x[:, 1]) <= 10)).tolist(),
        )
        api.rotor(row)
        return row

    left, right = [meshes[k].driver for k in api.score.NAMES]
    first = item("S8", left)
    if item("S8", right) != first:
        raise ValueError("Different driver")
    return pa.Table.from_pylist(
        [first, *(item(k, meshes[k].follower) for k in api.score.NAMES)], schema=mesh.PARTS
    )


def study():
    paths = sources()
    row = dict(
        rules_json=paths["rules-peak-contacts.json"].read_text(),
        plan_json=paths["peak-contact-plan.json"].read_text(),
        results_json=paths["peak-contacts.json"].read_text(),
        plan_sha256=digest(paths["peak-contact-plan.json"]),
    )
    return pa.Table.from_pylist([row], schema=STUDY)


def original(runner):
    cfg, meta = runner.inputs()
    plan = runner.op.cycles.s.validate(runner.PLAN, api.PLAN)
    results = json.loads(runner.REPORT.read_bytes())
    if (
        any(plan[k] != v for k, v in meta.items())
        or plan["calibration"] != digest(runner.CONTROL)
        or plan["source"] != digest(runner.study.OUT)
        or results["plan"] != api.PLAN
        or digest(runner.RAW) != results["archive"]
        or json.loads(runner.study.OUT.read_bytes())["archive"] != digest(runner.study.RAW)
        or results["traversals"] != 2
    ):
        raise ValueError("Changed simulation inputs")
    raw = runner.store.read(runner.RAW, runner.LIMIT)
    if api.score.stamp(raw) != results["payload"]:
        raise ValueError("Incorrect archive")
    replay = api.score.score(plan["peaks"], raw)
    for k, value in replay.items():
        if api.score.stamp(results[k]) != api.score.stamp(value):
            raise ValueError("Different reaction summary")
    return cfg, plan, raw


def compute(engine, library, frame, x):
    with sim.engine.forces(engine, sim.pair.pieces(frame, x), path=library) as field:
        if field.version != sim.pair.VERSION:
            raise ValueError("Wrong force engine")
        e, f = field.compute(x)
    if not np.isfinite(f).all() or not np.isfinite(e):
        raise ValueError("Invalid potential measurement")
    return float(e), f


def atomic(i, stage, key, energy, raw):
    n = api.SHAPES["S8"][0] + api.SHAPES[key][0]
    pin = hashlib.sha256(raw).hexdigest()
    a = api.gear_states.array(n, raw, pin)
    return dict(
        id=i,
        stage=stage,
        drawing=key,
        state_sha256=pin,
        energy_eV=energy,
        positions_angstrom=a[:, :3].tolist(),
        forces_eV_A=a[:, 3:].tolist(),
    )


def measurement(engine, library, frame, i, event, raw, offset, path):
    """Recompute the initial state even for a stopped optimizer."""
    row = api.entry(i, event, raw, offset)
    key = row["drawing"]
    x = frame.positions(frame.zeros())
    e, f = compute(engine, library, frame, x)
    props = sim.check.evaluate(frame, x, f)
    api.score.rigid_consistency(event, props["contact"])
    start = atomic(i, "initial", key, e, sim.pair.encode(x, f))
    finish = None
    if row["stop"] is None:
        if (
            props != raw["start"]
            or abs(raw["solver"]["initial_eV"] - e) > 2e-6
            or path.resolve(strict=True) != path
            or path.stat().st_size != 48 * len(x)
        ):
            raise ValueError("Different initial reading or unexpected endpoint path")
        body = path.read_bytes()
        sim.recover(frame, raw, body)
        finish = atomic(i, "relaxed", key, raw["energy_eV"], body)
    elif path.exists() or path.is_symlink():
        raise ValueError("Unexpected state file")
    row.update(
        initial_sha256=start["state_sha256"],
        initial_energy_eV=e,
        measurement_json=encoded(raw),
        peak_json=encoded(event),
    )
    return row, start, finish


def prepare(dest, root, runner, library):
    cfg, plan, raw = original(runner)
    root = root.resolve(strict=True)
    _, regenerated, meshes = runner.prepare(plan["source"], plan["calibration"])
    if regenerated != plan:
        raise ValueError("Changed rigid trajectories")
    engine = sim.configure(cfg, library)
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    package.store(pkg, "rotors", "geometry", "geometry", rotors(meshes))
    package.store(pkg, "study", "practice", "practice", study())
    readings = []
    count = 0
    batch = {"initial": [], "relaxed": []}

    def save(stage):
        buffer = batch[stage]
        if buffer:
            part = f"{stage}-{buffer[0]['id']:03d}"
            package.store(pkg, "states", stage, part, pa.Table.from_pylist(buffer, schema=STATES))
            buffer.clear()

    for i, event, key in runner.jobs(plan):
        frame = sim.body(meshes[key[-1]], event)
        path = runner.paths(root, "measure", i)[1]
        row, start, end = measurement(engine, library, frame, i, event, raw[i], count, path)
        readings.append(row)
        count += int(end is not None)
        for stage, data in (("initial", start), ("relaxed", end)):
            if data is not None:
                batch[stage].append(data)
                if len(batch[stage]) == CHUNK:
                    save(stage)
        if (i + 1) % 32 == 0:
            print("Poses", i + 1, "endpoints", count, flush=True)
    for stage in batch:
        save(stage)
    package.store(
        pkg, "contacts", "practice", "practice", pa.Table.from_pylist(readings, schema=CONTACTS)
    )
    pkg.finish(
        CARD, "AtomPile Peak Contacts", "contacts", {k: turn_live.CAD[k] for k in ("S8", "H16")}
    )
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals or api.grade(db)["completed"] != count:
        raise ValueError("Changed pose counts")
    return dict(
        **integrity.verify(dest, sha256=sha), **details(), counts=db.counts, card=digest(CARD)
    )


def inspect(db, stage, engine=None, library=None):
    sites = count = valid = 0
    h = hashlib.sha256()
    for sample in api.states(db, stage):
        row = sample.row
        pin = row[stage + "_sha256"]
        if engine is not None:
            body = sample.assembly
            x = sample.values[:, :3].copy()
            frame = sim.Fixed(body.driver, body.follower, body.axis)
            energy, forces = compute(engine, library, frame, x)
            if energy != sample.energy_eV or sim.state_digest(sim.pair.encode(x, forces)) != pin:
                raise ValueError(f"Changed independent force calculation at {stage} {row['id']}")
        h.update(bytes.fromhex(pin))
        sites += len(sample.values)
        count += 1
        valid += int(row["valid"])
        if count % 64 == 0:
            print("Checked", stage, count, "states", sites, "atoms", flush=True)
    return dict(count=count, valid=valid, atoms=sites, sha256=h.hexdigest())


def check(folder, sha, runner, *, public=False, library=None):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(path) for k, path in sources().items()):
            raise ValueError("Changed provenance")
    cfg, plan, raw = original(runner)
    db = api.evidence(folder, sha256=sha)
    mesh.rim_archive.same(db, "study", "practice", study())
    for i, row in enumerate(api.contacts(db)):
        if row["measurement_json"] != encoded(raw[i]) or row["peak_json"] != encoded(
            plan["peaks"][i // 2]
        ):
            raise ValueError("Different raw record")
    result = api.grade(db)
    engine = sim.configure(cfg, library) if library is not None else None
    panels = {k: inspect(db, k, engine, library) for k in ("initial", "relaxed")}
    if (
        panels["initial"]["count"] != result["poses"]
        or panels["relaxed"]["count"] != result["completed"]
        or any(v["valid"] != result["valid"] for v in panels.values())
    ):
        raise ValueError("Changed atom coverage")
    return dict(
        dataset=db.sha256,
        counts=db.counts,
        **details(),
        verified=panels,
        states=sum(a["count"] for a in panels.values()),
        atom_records=sum(a["atoms"] for a in panels.values()),
        reasons=result["reasons"],
    )
