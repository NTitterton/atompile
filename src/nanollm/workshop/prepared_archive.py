"""Reassemble the pre-settled gears and audit each force measurement against its source."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa

from atompile import integrity
from atompile import prepared_contacts as api
from atompile.fetch import digest
from atompile.release import Package
from nanollm.gears import turn_live
from nanollm.rival import package

from . import contact_bending as separated
from . import contact_preparation as job
from . import peak_archive as original
from .body_archive import BOOL, FLOAT, INT, TEXT, VECTOR, encoded

NAME = "prepared-contacts"
FOLDER = Path("artifacts/experiments") / NAME
CARD = Path("cards/prepared-contacts.md")
RECEIPT = Path("reports/prepared-contacts-dataset.json")
PROOF = Path("reports/prepared-contacts-audit.json")
sim = job.sim
mesh = original.mesh
FILES = dict(
    preparation="rules-contact-preparation.json",
    bending="rules-contact-bending.json",
    reference="separated-gears.json",
    frozen="contact-preparation.json",
    relaxed="prepared-holds.json",
)
RULES = ("contact-preparation", "contact-bending")
REPORTS = (
    "separated-gears",
    "contact-preparation",
    "prepared-holds",
    "peak-contacts",
    "peak-contacts-dataset",
)
RAW = ("separated-gears", "contact-preparation", "prepared-holds")
MODULES = (api, api.test, api.test.bend, job, separated, original, *original.MODULES)
STUDY = pa.schema({k + "_json": TEXT for k in FILES})
COMPARISONS = pa.schema(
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
        A_nN=FLOAT,
        B_nN=FLOAT,
        C_nN=FLOAT,
        D_nN=FLOAT,
        B_flags=pa.list_(TEXT),
        C_flags=pa.list_(TEXT),
        D_flags=pa.list_(TEXT),
        D_scheduled=BOOL,
        D_attempted=BOOL,
        D_stop=TEXT,
        matched_ABC=BOOL,
        matched_CD=BOOL,
        max_shift_A=FLOAT,
        same=BOOL,
        C_sha256=TEXT,
        frozen_row=INT,
        frozen_sha256=TEXT,
        frozen_eV=FLOAT,
        relaxed_row=INT,
        relaxed_sha256=TEXT,
        relaxed_eV=FLOAT,
        original_json=TEXT,
        frozen_json=TEXT,
        path_json=TEXT,
    )
)
CONTROL = pa.schema(
    dict(
        drawing=TEXT,
        span_A=INT,
        energy_eV=FLOAT,
        state_sha256=TEXT,
        solver_json=TEXT,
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


def study():
    paths = sources()
    return pa.Table.from_pylist(
        [{k + "_json": paths[name].read_text() for k, name in FILES.items()}], schema=STUDY
    )


def controls(shapes, batch):
    values = []
    for key, item in zip(api.test.bend.KEYS, batch, strict=True):
        _, a = api.test.bend.unpack(shapes, key, item)
        values.append(
            dict(
                drawing=key[0],
                span_A=key[1],
                energy_eV=item["energy_eV"],
                state_sha256=item["sha256"],
                solver_json=encoded({k: v for k, v in item.items() if k != "binary"}),
                positions_angstrom=a[:, :3].tolist(),
                forces_eV_A=a[:, 3:].tolist(),
            )
        )
    return pa.Table.from_pylist(values, schema=CONTROL)


def inputs(runner, previous):
    if digest(runner.earlier.BASE) != api.SEPARATE:
        raise ValueError("Use the original controls")
    db, env, meta = runner.base(SimpleNamespace(folder=previous, phase="holds", frozen=api.FROZEN))
    if db.sha256 != api.PEAKS:
        raise ValueError("Different Peak Contacts measurements")
    final = runner.store.read(runner.raw_path(runner.PREPARED), runner.LIMIT)
    summary = api.test.compare(env["rows"], env["initial"], final)
    doc = runner.receipt(meta, final, runner.PREPARED, summary)
    runner.op.write_once(runner.PREPARED, runner.encode(doc), True)
    isolated = runner.store.read(runner.earlier.ATOMS, runner.earlier.LIMIT)
    return db, env, dict(zip(api.test.selection(), final, strict=True)), isolated


def comparison(row, first, last, counts):
    data = api.entry(row, first, last, counts)
    return dict(
        **data,
        original_json=encoded(row),
        frozen_json=encoded(first),
        path_json=None if last is None else encoded(last),
    )


def atomic(engine, library, frame, item, path):
    """Re-evaluate B at fixed sites. Restore D exactly, including flagged endpoints."""
    i = item["id"]
    name = item["drawing"]
    start = finish = None
    if item["frozen_row"] is not None:
        x = frame.positions(frame.zeros())
        e, f = original.compute(engine, library, frame, x)
        start = original.atomic(i, "frozen", name, e, sim.pair.encode(x, f))
        if e != item["frozen_eV"] or start["state_sha256"] != item["frozen_sha256"]:
            raise ValueError("Failed to reproduce frozen sites")
    if item["relaxed_row"] is not None:
        if path.resolve(strict=True) != path or path.stat().st_size != 48 * len(frame.hub):
            raise ValueError("Unexpected saved state")
        raw = path.read_bytes()
        finish = original.atomic(i, "relaxed", name, item["relaxed_eV"], raw)
        if finish["state_sha256"] != item["relaxed_sha256"]:
            raise ValueError("Different endpoint")
    elif path is not None and (path.is_symlink() or path.exists()):
        raise ValueError("Unexpected endpoint for skipped or stopped trial")
    return start, finish


def prepare(dest, root, runner, library, previous):
    old, env, paths, refs = inputs(runner, previous)
    root = root.resolve(strict=True)
    engine = sim.configure(runner.peaks.inputs()[0], library)
    pkg = Package(dest, link_large=True)
    for name, path in sources().items():
        pkg.add(path, "provenance/" + name)
    shapes = list(api.held.rows(old, "rotors", "geometry"))
    package.store(
        pkg, "rotors", "geometry", "geometry", pa.Table.from_pylist(shapes, schema=mesh.PARTS)
    )
    package.store(pkg, "study", "practice", "practice", study())
    package.store(pkg, "isolated", "control", "control", controls(env["bodies"], refs))
    data = []
    offsets = dict.fromkeys(api.STAGES, 0)
    batch = {k: [] for k in api.STAGES}

    def save(stage):
        buffer = batch[stage]
        if buffer:
            part = f"{stage}-{buffer[0]['id']:03d}"
            package.store(
                pkg, "states", stage, part, pa.Table.from_pylist(buffer, schema=original.STATES)
            )
            buffer.clear()

    for i, row in enumerate(env["rows"]):
        first = env["initial"][i]
        runner.prepared(env, i, observed=first)
        item = comparison(row, first, paths.get(i), offsets)
        data.append(item)
        frame, _ = job.setup(env["bodies"], env["points"], row)
        path = runner.peaks.paths(root, "measure", i)[1] if i in paths else None
        pair = atomic(engine, library, frame, item, path)
        for stage, raw in zip(api.STAGES, pair, strict=True):
            if raw is not None:
                batch[stage].append(raw)
                if len(batch[stage]) == original.CHUNK:
                    save(stage)
        if (i + 1) % 32 == 0:
            print(i + 1, offsets, flush=True)
    for stage in batch:
        save(stage)
    package.store(
        pkg, "comparisons", "practice", "practice", pa.Table.from_pylist(data, schema=COMPARISONS)
    )
    pkg.finish(
        CARD,
        "AtomPile Prepared Contacts",
        "comparisons",
        {k: turn_live.CAD[k] for k in ("S8", "H16")},
    )
    sha = digest(dest / "manifest.json")
    db = api.evidence(dest, sha256=sha)
    if db.counts != pkg.totals or api.grade(db)["relaxed"]["finished"] != offsets["relaxed"]:
        raise ValueError("Different endpoint counts")
    return dict(
        **integrity.verify(dest, sha256=sha), **details(), counts=db.counts, card=digest(CARD)
    )


def remeasure(engine, library, frame, x, energy, pin, *, isolated=False):
    if engine is None:
        return
    body = sim.Fixed(frame.driver, frame.follower, frame.axis)
    compute = separated.force if isolated else original.compute
    e, f = compute(engine, library, body, x)
    if e != energy or sim.state_digest(sim.pair.encode(x, f)) != pin:
        raise ValueError("Changed energy or atomic forces")


def check(folder, sha, runner, *, public=False, library=None, previous=api.held.ROOT):
    if not public:
        integrity.verify(folder, sha256=sha)
        if any(digest(folder / "provenance" / k) != digest(path) for k, path in sources().items()):
            raise ValueError("Changed provenance")
    old, env, paths, controls_in = inputs(runner, previous)
    db = api.evidence(folder, sha256=sha)
    mesh.rim_archive.same(db, "study", "practice", study())
    if list(api.isolated(db)) != controls_in:
        raise ValueError("Different separated controls")
    offsets = dict.fromkeys(api.STAGES, 0)
    for i, trial in enumerate(api.trials(db)):
        expected = comparison(env["rows"][i], env["initial"][i], paths.get(i), offsets)
        if trial != expected:
            raise ValueError("Different recorded hold")
        runner.prepared(env, i, observed=env["initial"][i])
    score = api.grade(db)
    refs = api.references(db)
    engine = sim.configure(runner.peaks.inputs()[0], library) if library is not None else None
    sites = 0
    for key, item in zip(api.test.bend.KEYS, controls_in, strict=True):
        frame, a = api.test.bend.unpack(refs[0], key, item)
        sites += len(a)
        remeasure(
            engine,
            library,
            frame,
            a[:, :3].copy(),
            item["energy_eV"],
            item["sha256"],
            isolated=True,
        )
    panels = {}
    matched = same = 0
    for stage in api.STAGES:
        h = hashlib.sha256()
        n = atoms = valid = 0
        endpoints = dict(runner.previous_states(old, env)) if stage == "relaxed" else {}
        for sample in api.states(db, stage, refs=refs):
            item = sample.row
            pin = item[stage + "_sha256"]
            remeasure(
                engine, library, sample.assembly, sample.values[:, :3].copy(), sample.energy_eV, pin
            )
            if stage == "relaxed" and item["matched_CD"]:
                delta = api.compare(endpoints[item["id"]], sample)
                matched += 1
                same += int(delta["same"])
            h.update(bytes.fromhex(pin))
            atoms += len(sample.values)
            valid += int(item["valid"])
            n += 1
            if n % 64 == 0:
                print(stage, n, atoms, flush=True)
        if n != offsets[stage] or valid != score[stage]["valid"]:
            raise ValueError("Different stage coverage")
        panels[stage] = dict(count=n, valid=valid, atoms=atoms, sha256=h.hexdigest())
    groups = score["relaxed"]["groups"]
    if matched != sum(r["matched"] for r in groups.values()) or same != sum(
        r["same"] for r in groups.values()
    ):
        raise ValueError("Different site comparisons")
    return dict(
        dataset=sha,
        previous=old.sha256,
        counts=db.counts,
        **details(),
        verified=panels,
        triples=score["frozen"]["triples"],
        matched=matched,
        same=same,
        controls=dict(count=len(controls_in), atoms=sites),
        states=sum(offsets.values()) + len(controls_in),
        atom_records=sum(d["atoms"] for d in panels.values()) + sites,
    )
